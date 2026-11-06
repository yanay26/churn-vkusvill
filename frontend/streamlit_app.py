# Интерфейс: вход, расчёт, история запусков, сведения о модели
import os
from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st

# Адрес сервера. Можно задать через переменную окружения CHURN_API_URL
API_URL = os.environ.get("CHURN_API_URL", "http://127.0.0.1:8000")

# Группы риска: ключ из ответа сервера и подпись на карточке
GROUPS = [("высокий", "Высокий риск"), ("средний", "Средний риск"), ("низкий", "Низкий риск")]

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


def show_result(result: dict) -> None:
    info = result["info"]
    cards = result["cards"]

    # Строка с итогами загрузки. Предупреждение показываем, только если часть строк отброшена
    st.caption(f"Загружено: {fmt_int(info['orders'])} заказов от {fmt_int(info['clients'])} клиентов, "
               f"период {info['date_min']} – {info['date_max']}")
    if info["dropped"] > 0:
        st.warning(f"Не учтено {fmt_int(info['dropped'])} строк с ошибками в данных "
                   f"(пустые значения, отрицательные суммы или дубликаты)")

    # Четыре карточки: активные клиенты и три группы риска
    columns = st.columns(4)
    columns[0].metric("Активные клиенты", fmt_int(cards["total"]))
    columns[0].caption("с недавними заказами")
    for column, (key, label) in zip(columns[1:], GROUPS):
        group = cards["groups"][key]
        column.metric(label, fmt_int(group["clients"]))
        column.caption(f"{fmt_pct(group['share'])} активных клиентов")

    # График причин риска, только для клиентов высокого риска
    st.subheader("Из-за чего клиенты высокого риска")
    reasons = pd.DataFrame(result["reasons"])
    reasons["Причина"] = reasons["reason"].str.capitalize()
    reasons["Клиентов"] = reasons["clients"]
    chart = (
        alt.Chart(reasons)
        .mark_bar()
        .encode(
            y=alt.Y("Причина:N", sort=None, title=None),  # sort=None оставляет порядок причин как пришёл
            x=alt.X("Клиентов:Q", title="Клиентов"),
            tooltip=["Причина", "Клиентов"],
        )
        .properties(height=220)
    )
    st.altair_chart(chart)

    # Таблица клиентов с самым высоким риском. Сортировка по клику на заголовок встроена в Streamlit
    st.subheader("Клиенты с наибольшим риском")
    top = pd.DataFrame(result["top"])
    st.caption(f"Показаны первые {len(top)} клиентов с самой высокой вероятностью оттока. "
               f"Чтобы отсортировать, нажмите на заголовок колонки. Все клиенты: кнопка ниже.")
    st.dataframe(top, hide_index=True)

    st.download_button(
        "Скачать полный список",
        data=st.session_state["result_csv"],
        file_name=f"churn_run_{result['run_id']}.csv",
        mime="text/csv",
    )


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
                    # Полный список забираем сразу: Streamlit перерисовывает страницу при любом клике,
                    # и без этого кнопка скачивания запускала бы лишний запрос
                    csv_resp = call("GET", f"/runs/{result['run_id']}/download")
                    st.session_state["result"] = result
                    st.session_state["result_csv"] = csv_resp.content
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