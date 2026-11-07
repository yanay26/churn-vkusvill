# Интерфейс: вход, расчёт, история запусков, сведения о модели
import os
import time
from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st

# Адрес сервера. Можно задать через переменную окружения CHURN_API_URL
API_URL = os.environ.get("CHURN_API_URL", "http://127.0.0.1:8000")

# Группы риска: ключ из ответа сервера и подпись на карточке
GROUPS = [("высокий", "Высокий риск"), ("средний", "Средний риск"), ("низкий", "Низкий риск")]
RISK_COLORS = {"высокий": "#e5484d", "средний": "#f59e0b", "низкий": "#2f9e5b"}
# Порядок признаков риска в выпадающем списке
REASONS = ["давно не покупал", "снизил частоту", "снизил средний чек", "снизил сумму", "редко покупает", "другое"]
PAGE_SIZE = 30   # строк в таблице на одной странице

st.set_page_config(page_title="Прогноз оттока клиентов", layout="wide")


class SessionExpired(Exception):
    # Токен просрочен или недействителен, нужно войти заново
    pass


def call(method: str, path: str, **kwargs) -> requests.Response:
    # Один запрос к серверу. Токен добавляем сами, сетевые ошибки превращаем в понятный текст
    headers = {}
    token = st.session_state.get("token")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.request(method, API_URL + path, headers=headers, timeout=180, **kwargs)
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Не удалось связаться с сервером расчётов. Проверьте, что он запущен, и повторите.")
    except requests.exceptions.Timeout:
        raise RuntimeError("Сервер отвечает слишком долго. Попробуйте ещё раз или загрузите файл поменьше.")
    if resp.status_code == 401 and token:
        raise SessionExpired()
    return resp


def error_text(resp: requests.Response) -> str:
    # Берём текст ошибки из ответа сервера, если он там есть
    try:
        detail = resp.json().get("detail")
    except ValueError:
        detail = None
    return detail if isinstance(detail, str) else "неизвестная ошибка"


def fmt_int(n: int) -> str:
    # 225065 -> «225 065»
    return f"{n:,}".replace(",", " ")


def fmt_pct(share: float) -> str:
    # 0.1227 -> «12,3%»
    return f"{share * 100:.1f}%".replace(".", ",")


def login_screen() -> None:
    st.title("Прогноз оттока клиентов")
    # Сообщение после выхода по истёкшей сессии
    notice = st.session_state.pop("notice", None)
    if notice:
        st.warning(notice)
    _, middle, _ = st.columns([1, 1, 1])
    with middle:
        with st.form("login"):
            username = st.text_input("Логин")
            password = st.text_input("Пароль", type="password")
            submitted = st.form_submit_button("Войти")
        if not submitted:
            return
        if not username or not password:
            st.error("Введите логин и пароль")
            return
        try:
            resp = call("POST", "/auth/login", data={"username": username, "password": password})
        except RuntimeError as e:
            st.error(str(e))
            return
        if resp.status_code == 401:
            st.error("Неверный логин или пароль")
            return
        if not resp.ok:
            st.error("Не удалось выполнить вход. Попробуйте позже.")
            return
        # Запоминаем токен, дальше он добавляется ко всем запросам
        data = resp.json()
        st.session_state["token"] = data["access_token"]
        st.session_state["username"] = data["username"]
        st.rerun()


def fetch(path: str, params: dict):
    # Запрос к серверу с понятной ошибкой. Пустые фильтры в запрос не добавляем
    resp = call("GET", path, params={k: v for k, v in params.items() if v})
    if not resp.ok:
        raise RuntimeError(f"Не удалось получить данные: {error_text(resp)}")
    return resp


# Результаты запросов запоминаем: Streamlit перерисовывает страницу при любом клике,
# и без этого каждый клик отправлял бы новый запрос. run_key меняется при каждом новом расчёте
@st.cache_data(show_spinner=False, max_entries=100)
def fetch_page(run_key: float, run_id: int, filters: tuple, page: int) -> dict:
    keys = ("client_type", "risk_group", "reason", "q")
    params = dict(zip(keys, filters), page=page, page_size=PAGE_SIZE)
    return fetch(f"/runs/{run_id}/clients", params).json()


@st.cache_data(show_spinner=False, max_entries=20)
def fetch_csv(run_key: float, run_id: int, filters: tuple) -> bytes:
    keys = ("client_type", "risk_group", "reason", "q")
    return fetch(f"/runs/{run_id}/download", dict(zip(keys, filters))).content


def big_number(value: str, color: str) -> None:
    # Крупное число нужного цвета (обычная метрика Streamlit цвет не меняет)
    st.markdown(f"<div style='font-size:2.2rem;font-weight:700;color:{color};line-height:1.2'>{value}</div>",
                unsafe_allow_html=True)


def show_forecast(result: dict, part: pd.DataFrame, filtered: bool) -> None:
    # Прогноз на ближайший месяц: число (для выбранных клиентов) и график по месяцам (всегда по всем)
    fc = result["forecast"]
    expected, total = part["proba_sum"].sum(), int(part["clients"].sum())
    st.subheader(f"Ожидаемый отток: {fc['label']}")
    st.caption(f"{fc['start']} – {fc['end']}")
    big_number(f"≈ {fmt_int(round(expected))} клиентов", "#1f2430")
    share = expected / total if total else 0.0
    st.caption(f"{fmt_pct(share)} от {'выбранных' if filtered else 'активных'} клиентов ({fmt_int(total)})")

    # График: синие столбцы это факт, оранжевый столбец это прогноз по всем клиентам
    rows = [{"Месяц": h["label"], "Отток": round(h["share"] * 100, 1), "Тип": "Факт"} for h in result["history"]]
    rows.append({"Месяц": fc["label"], "Отток": round(fc["share"] * 100, 1), "Тип": "Прогноз"})
    data = pd.DataFrame(rows)
    base = alt.Chart(data).encode(x=alt.X("Месяц:N", sort=None, title=None))
    bars = base.mark_bar().encode(
        y=alt.Y("Отток:Q", title="Ушло клиентов за месяц, % от активных"),
        color=alt.Color("Тип:N", scale=alt.Scale(domain=["Факт", "Прогноз"], range=["#2a78d6", "#eb6834"]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["Месяц", "Отток", "Тип"],
    )
    labels = base.mark_text(dy=-6, fontSize=11).encode(y="Отток:Q", text="Отток:Q")
    st.altair_chart((bars + labels).properties(height=260))
    st.caption("График всегда по всем клиентам, фильтр типа клиента его не меняет.")


def show_cards(part: pd.DataFrame) -> None:
    # Четыре карточки: активные клиенты и три группы риска (числа своего цвета)
    st.subheader("Общая ситуация")
    total = int(part["clients"].sum())
    by_group = part.groupby("risk_group")["clients"].sum()
    columns = st.columns(4)
    columns[0].caption("Активные клиенты")
    with columns[0]:
        big_number(fmt_int(total), "#1f2430")
    columns[0].caption("с недавними заказами")
    for column, (key, label) in zip(columns[1:], GROUPS):
        n = int(by_group.get(key, 0))
        column.caption(label)
        with column:
            big_number(fmt_int(n), RISK_COLORS[key])
        column.caption(f"{fmt_pct(n / total if total else 0)} активных клиентов")


def show_signals(result: dict, part: pd.DataFrame) -> None:
    # Кольцо по группам риска и блок «признаки риска и что делать» для высокого и среднего риска
    st.subheader("Распределение и признаки риска")
    left, right = st.columns([1, 2])

    by_group = part.groupby("risk_group")["clients"].sum().reindex([g for g, _ in GROUPS]).fillna(0)
    ring = pd.DataFrame({"Группа": [label for _, label in GROUPS], "Клиентов": by_group.to_numpy()})
    colors = [RISK_COLORS[g] for g, _ in GROUPS]
    ring_chart = (
        alt.Chart(ring).mark_arc(innerRadius=60)
        .encode(theta="Клиентов:Q",
                color=alt.Color("Группа:N", sort=None, scale=alt.Scale(domain=list(ring["Группа"]), range=colors),
                                legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["Группа", "Клиентов"])
        .properties(height=260)
    )
    left.altair_chart(ring_chart)

    risky = part[part["risk_group"].isin(["высокий", "средний"])]
    pivot = risky.pivot_table(index="reason", columns="risk_group", values="clients", aggfunc="sum", fill_value=0)
    pivot = pivot.reindex(columns=["высокий", "средний"], fill_value=0)
    # Сначала самые частые признаки, «другое» всегда последнее
    order = [r for r in pivot.sum(axis=1).sort_values(ascending=False).index if r != "другое"]
    order += ["другое"] if "другое" in pivot.index else []
    pivot = pivot.reindex(order)
    if pivot.empty:
        right.info("Нет клиентов высокого и среднего риска")
        return

    long = pivot.reset_index().melt(id_vars="reason", var_name="risk_group", value_name="Клиентов")
    long["Признак"] = long["reason"].str.capitalize()
    long["Группа"] = long["risk_group"].str.capitalize()
    bars = (
        alt.Chart(long).mark_bar()
        .encode(y=alt.Y("Признак:N", sort=[r.capitalize() for r in order], title=None),
                x=alt.X("Клиентов:Q", title="Клиентов высокого и среднего риска"),
                color=alt.Color("Группа:N", scale=alt.Scale(domain=["Высокий", "Средний"],
                                                            range=[RISK_COLORS["высокий"], RISK_COLORS["средний"]]),
                                legend=alt.Legend(title=None, orient="top")),
                tooltip=["Признак", "Группа", "Клиентов"])
        .properties(height=220)
    )
    right.altair_chart(bars)
    table = pd.DataFrame({
        "Признак риска": [r.capitalize() for r in order],
        "Высокий риск": pivot["высокий"].astype(int).to_numpy(),
        "Средний риск": pivot["средний"].astype(int).to_numpy(),
        "Что делать": [result["actions"].get(r, "") for r in order],
    })
    right.dataframe(table, hide_index=True)


def show_clients(result: dict, part: pd.DataFrame, client_type: str | None) -> None:
    # Таблица клиентов: отбор по группе, признаку и ID, листание по страницам, скачивание
    st.subheader("Клиенты на проверку")
    if client_type in (None, "ценный"):
        n = int(part[(part["client_type"] == "ценный") & (part["risk_group"] == "высокий")]["clients"].sum())
        if n > 0:
            st.info(f"Ценных клиентов высокого риска: **{fmt_int(n)}**. Начните с них.")

    reasons = [r for r in REASONS if r in set(result_reasons(result))]
    c1, c2, c3 = st.columns(3)
    group_label = c1.selectbox("Группа риска", ["Все"] + [label for _, label in GROUPS])
    reason_label = c2.selectbox("Признак риска", ["Все"] + [r.capitalize() for r in reasons])
    query = c3.text_input("Поиск по ID клиента")

    risk_group = None if group_label == "Все" else group_label.split()[0].lower()
    reason = None if reason_label == "Все" else reason_label.lower()
    filters = (client_type, risk_group, reason, query.strip() or None)

    # При смене любого фильтра возвращаемся на первую страницу
    if st.session_state.get("table_filters") != filters:
        st.session_state["table_filters"] = filters
        st.session_state["table_page"] = 1

    run_key, run_id = st.session_state["result_key"], result["run_id"]
    page = int(st.session_state.get("table_page", 1))
    data = fetch_page(run_key, run_id, filters, page)
    pages = max(1, -(-data["total"] // PAGE_SIZE))
    if data["total"] == 0:
        st.warning("По выбранным условиям клиентов нет")
        return

    table = pd.DataFrame(data["rows"])
    # Две колонки остаются только в скачанном файле, чтобы таблица на экране не была слишком широкой
    table = table.drop(columns=[c for c in table.columns if c.startswith("Покупок за предыдущие") or c == "Средний чек"])
    st.dataframe(table, hide_index=True)
    st.caption(f"Найдено клиентов: {fmt_int(data['total'])}. Страница {min(page, pages)} из {pages}. "
               f"Чтобы отсортировать страницу, нажмите на заголовок колонки.")
    if pages > 1:
        st.number_input("Страница", min_value=1, max_value=pages, step=1, key="table_page")

    # Скачивание: выбранные клиенты (с учётом всех фильтров) и полный список запуска
    selected = any(filters)
    d1, d2 = st.columns(2)
    d1.download_button(
        "Скачать выбранное" if selected else "Скачать список",
        data=fetch_csv(run_key, run_id, filters) if selected else st.session_state["result_csv"],
        file_name=f"churn_run_{run_id}{'_selected' if selected else ''}.csv",
        mime="text/csv",
    )
    if selected:
        d2.download_button("Скачать полный список", data=st.session_state["result_csv"],
                           file_name=f"churn_run_{run_id}.csv", mime="text/csv")


def result_reasons(result: dict) -> list:
    # Какие признаки риска вообще встречаются в этом расчёте
    return sorted({row["reason"] for row in result["summary"]})


def show_result(result: dict) -> None:
    info = result["info"]
    summary = pd.DataFrame(result["summary"])

    # Строка с итогами загрузки. Предупреждение показываем, только если часть строк отброшена
    st.caption(f"Загружено: {fmt_int(info['orders'])} заказов от {fmt_int(info['clients'])} клиентов, "
               f"период {info['date_min']} – {info['date_max']}")
    if info["dropped"] > 0:
        st.warning(f"Не учтено {fmt_int(info['dropped'])} строк с ошибками в данных "
                   f"(пустые значения, отрицательные суммы или дубликаты)")

    # Место под прогноз резервируем сверху, а заполняем после выбора типа клиента
    forecast_box = st.container()

    type_label = st.selectbox("Тип клиента", ["Все", "Новый", "Ценный", "Обычный"],
                              help="Новый: первый заказ не раньше 90 дней назад. Ценный: верхние 20% активных "
                                   "клиентов по сумме покупок за 90 дней. Остальные: обычные. "
                                   "Фильтр действует на всё ниже, кроме графика по месяцам.")
    client_type = None if type_label == "Все" else type_label.lower()
    part = summary if client_type is None else summary[summary["client_type"] == client_type]

    with forecast_box:
        show_forecast(result, part, client_type is not None)
    show_cards(part)
    show_signals(result, part)
    show_clients(result, part, client_type)


def tab_calc() -> None:
    file = st.file_uploader("Файл с заказами (CSV, Excel или Parquet)", type=["csv", "xlsx", "xls", "parquet"])
    if st.button("Рассчитать", type="primary"):
        if file is None:
            st.error("Сначала загрузите файл с заказами")
        else:
            with st.spinner("Считаем..."):
                resp = call("POST", "/runs", files={"file": (file.name, file.getvalue())})
                if resp.ok:
                    result = resp.json()
                    # Полный список забираем сразу: так кнопка скачивания не запускает лишний запрос
                    csv_resp = call("GET", f"/runs/{result['run_id']}/download")
                    st.session_state["result"] = result
                    st.session_state["result_csv"] = csv_resp.content
                    st.session_state["result_key"] = time.time()
                    st.session_state["table_page"] = 1
            if resp.status_code == 422:
                st.error(f"Файл не подходит: {error_text(resp)}")
            elif not resp.ok:
                st.error(f"Не удалось выполнить расчёт: {error_text(resp)}")

    # Последний результат остаётся на экране, пока аналитик переключается между вкладками
    if "result" in st.session_state:
        show_result(st.session_state["result"])


def tab_history() -> None:
    resp = call("GET", "/runs")
    if not resp.ok:
        st.error("Не удалось загрузить историю запусков")
        return
    runs = resp.json()
    if not runs:
        st.info("Запусков пока нет")
        return

    def when(r: dict) -> str:
        return datetime.fromisoformat(r["created_at"]).strftime("%d.%m.%Y %H:%M")

    table = pd.DataFrame({
        "Дата": [when(r) for r in runs],
        "Кто запускал": [r["username"] for r in runs],
        "Файл": [r["file_name"] for r in runs],
        "Клиентов": [r["n_clients"] for r in runs],
        "Высокий риск": [r["n_high"] for r in runs],
        "Средний риск": [r["n_medium"] for r in runs],
        "Низкий риск": [r["n_low"] for r in runs],
    })
    st.dataframe(table, hide_index=True)

    # Выбор запуска, чтобы скачать его полный список
    labels = {r["id"]: f"{when(r)} — {r['file_name']}" for r in runs}
    run_id = st.selectbox("Запуск", options=list(labels), format_func=lambda i: labels[i])
    csv_resp = call("GET", f"/runs/{run_id}/download")
    if csv_resp.ok:
        st.download_button("Скачать", data=csv_resp.content, file_name=f"churn_run_{run_id}.csv", mime="text/csv")
    else:
        st.error("Файл этого запуска недоступен")


def tab_model() -> None:
    resp = call("GET", "/model")
    if resp.status_code == 503:
        # Модель ещё не обучена
        st.warning(error_text(resp))
        return
    if not resp.ok:
        st.error("Не удалось загрузить сведения о модели")
        return
    m = resp.json()
    st.markdown(f"**Модель:** {m['name']}")
    st.markdown(f"**Дата обучения:** {m['trained_at']}")
    table = pd.DataFrame(m["rows"]).rename(
        columns={"metric": "Метрика", "value": "Значение", "meaning": "Что это значит"}
    )
    st.table(table.set_index("Метрика"))
    st.caption(m["note"])


def app_screen() -> None:
    # Шапка: заголовок, имя пользователя, кнопка выхода
    left, right = st.columns([6, 1])
    left.title("Прогноз оттока клиентов")
    left.caption(f"Вы вошли как {st.session_state['username']}")
    if right.button("Выйти"):
        st.session_state.clear()
        st.rerun()

    calc, history, model = st.tabs(["Расчёт", "История", "О модели"])
    with calc:
        tab_calc()
    with history:
        tab_history()
    with model:
        tab_model()


def main() -> None:
    # Нет токена: показываем вход, иначе основной экран
    if "token" not in st.session_state:
        login_screen()
        return
    try:
        app_screen()
    except SessionExpired:
        st.session_state.clear()
        st.session_state["notice"] = "Сессия истекла. Войдите снова."
        st.rerun()
    except RuntimeError as e:
        st.error(str(e))


main()