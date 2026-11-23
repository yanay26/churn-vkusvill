# Интерфейс: вход, главный экран (загрузка файла и результаты), «О модели», «История запусков»
import html
import os
import re
import time
from datetime import datetime

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# Адрес сервера. Можно задать через переменную окружения CHURN_API_URL
API_URL = os.environ.get("CHURN_API_URL", "http://127.0.0.1:8000")

# Группы риска: ключ из ответа сервера и подпись
GROUPS = [("высокий", "Высокий риск"), ("средний", "Средний риск"), ("низкий", "Низкий риск")]
RISK_COLORS = {"высокий": "#7A1220", "средний": "#F5EFC6", "низкий": "#E5E3DA"}   # sceptre red, transparent yellow, parcel
BLUE, RED, PURPLE = "#A5BCD6", "#7A1220", "#4A2E27"   # cerulean blue, sceptre red, potting soil
# Цвета бейджа группы риска в таблицах: фон и текст
BADGES = {"Высокий": ("#f0d9db", "#7A1220"), "Средний": ("#F5EFC6", "#53461C"), "Низкий": ("#E5E3DA", "#29100C")}
# Порядок признаков риска в списке фильтра
REASONS = ["давно не покупал", "снизил частоту", "снизил средний чек", "снизил сумму", "редко покупает", "другое"]
PAGE_SIZE = 30   # строк в таблице клиентов на одной странице
CARD_HEIGHT = 420          # высота всех трёх карточек с графиками на главном экране, пикселей
MODEL_CARD_HEIGHT = 400    # высота всех карточек с графиками на странице «О модели»
SHOW_TOP = 8     # сколько признаков показывать на графике «что повлияло на риск», остальные по галочке

st.set_page_config(page_title="Прогноз оттока клиентов", layout="wide")

# Оформление области загрузки как в макете: пунктирная рамка, значок и русские надписи.
# Стандартные английские надписи Streamlit скрываем и рисуем свои
st.markdown("""
<style>
[data-testid="stToolbar"], [data-testid="stDeployButton"] {display:none}
/* Основная кнопка «Рассчитать» в цвет палитры */
button[data-testid="stBaseButton-primary"] {background:#7A1220; border-color:#7A1220; color:#fff}
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primary"]:active {background:#5c0d18; border-color:#5c0d18; color:#fff}
button[data-testid="stBaseButton-primary"]:focus:not(:active) {border-color:#5c0d18; color:#fff}
[data-testid="stFileUploaderDropzone"] {
    display:flex; flex-direction:column; align-items:center; justify-content:center; gap:14px;
    padding:36px 16px; background:transparent;
    border:2px dashed #A5BCD6; border-radius:20px;
}
[data-testid="stFileUploaderDropzoneInstructions"] {order:1; display:flex; flex-direction:column; align-items:center; gap:14px}
[data-testid="stFileUploaderDropzoneInstructions"] * {font-size:0 !important; line-height:0}
[data-testid="stFileUploaderDropzoneInstructions"]::before {
    content:"\\2191"; width:56px; height:56px; border-radius:50%; background:#E5E3DA; color:#7A1220;
    display:flex; align-items:center; justify-content:center; font-size:1.6rem; line-height:1;
}
[data-testid="stFileUploaderDropzoneInstructions"]::after {
    content:"Перетащите CSV сюда или нажмите, чтобы выбрать"; font-size:1.15rem; line-height:1.4;
}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {order:2; padding:0.5rem 1.4rem}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] p {display:none}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after {content:"Выбрать файл"; font-size:1rem}
/* Когда файл выбран, подсказку и кнопку выбора прячем: остаётся только имя файла */
[data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {display:none}
[data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzone"] {padding:18px 16px}
</style>
""", unsafe_allow_html=True)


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


def plural(n: int, one: str, few: str, many: str) -> str:
    # 1 клиент, 2 клиента, 5 клиентов
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def fmt_pct(share: float) -> str:
    # 0.1227 -> «12,3%»
    return f"{share * 100:.1f}%".replace(".", ",")


def fmt_money(x: float) -> str:
    # 2700000 -> «≈ 2,7 млн ₽», 850000 -> «≈ 850 тыс. ₽»
    if x >= 1_000_000:
        return f"≈ {x / 1_000_000:.1f} млн ₽".replace(".", ",")
    if x >= 1_000:
        return f"≈ {round(x / 1_000)} тыс. ₽"
    return f"≈ {round(x)} ₽"


def login_screen() -> None:
    st.markdown("<div style='text-align:center;font-size:2.2rem;font-weight:600;margin:2rem 0'>"
                "Прогноз оттока клиентов</div>", unsafe_allow_html=True)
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


@st.cache_data(show_spinner=False, max_entries=200)
def fetch_explain(run_key: float, run_id: int, client_id: str) -> dict:
    # Объяснение риска клиента. Если сервер отказал, возвращаем его текст, чтобы показать на экране
    resp = call("GET", f"/runs/{run_id}/clients/{client_id}/explain")
    return resp.json() if resp.ok else {"error": error_text(resp)}


def kpi_card(value: str, caption: str, color: str) -> str:
    # Карточка с цветной полосой слева. HTML одной строкой, иначе Markdown примет отступы за код
    return (f"<div style='border:1px solid rgba(128,128,128,.25);border-left:4px solid {color};"
            f"border-radius:0 8px 8px 0;padding:10px 14px'>"
            f"<div style='font-size:1.7rem;font-weight:600;line-height:1.25'>{value}</div>"
            f"<div style='font-size:.85rem;opacity:.7'>{html.escape(caption)}</div></div>")


def badge_style(value: str) -> str:
    # Стиль ячейки «Группа риска»: цветной фон по группе
    colors = BADGES.get(value)
    return f"background-color:{colors[0]};color:{colors[1]};font-weight:500" if colors else ""


# ---------- Главный экран ----------

def upload_block() -> None:
    # Область загрузки. Расчёт запускается кнопкой «Рассчитать», когда файл выбран
    _, middle, _ = st.columns([1, 2, 1])   # область загрузки вдвое уже, по центру
    with middle:
        file = st.file_uploader("Файл с заказами", type=["csv", "xlsx", "xls", "parquet"],
                                label_visibility="collapsed")
        button = file is not None and st.columns([1, 2, 1])[1].button("Рассчитать", type="primary", use_container_width=True)
    if file is None:
        # Файл убрали: сбрасываем прошлую ошибку
        st.session_state["upload_error"] = None
    elif button:
        with st.spinner("Считаем..."):
            resp = call("POST", "/runs", files={"file": (file.name, file.getvalue())})
        if resp.ok:
            st.session_state["upload_error"] = None
            open_result(resp.json())
        elif resp.status_code == 422:
            st.session_state["upload_error"] = f"Файл не подходит: {error_text(resp)}"
        else:
            st.session_state["upload_error"] = f"Не удалось выполнить расчёт: {error_text(resp)}"
    if st.session_state.get("upload_error"):
        st.error(st.session_state["upload_error"])


def open_result(result: dict) -> None:
    # Делает результат запуска текущим: он показывается на главном экране
    st.session_state["result"] = result
    st.session_state["result_key"] = time.time()
    st.session_state["table_page"] = 1
    for key in ("explain_id", "table_pick", "explain_all"):
        st.session_state.pop(key, None)
    st.session_state["page"] = "main"


def show_forecast(column, result: dict, part: pd.DataFrame) -> None:
    # Прогноз на ближайший месяц: число для всех активных клиентов
    fc = result["forecast"]
    expected, total = part["proba_sum"].sum(), int(part["clients"].sum())
    share = expected / total if total else 0.0
    column.markdown(f"**Прогноз оттока, {fc['label']}**")
    column.markdown(f"<div style='font-size:2rem;font-weight:600;line-height:1.2'>≈ {fmt_int(round(expected))} {plural(round(expected), 'клиент', 'клиента', 'клиентов')} "
                    f"<span style='font-size:1rem;font-weight:400;opacity:.7'>({fmt_pct(share)})</span></div>",
                    unsafe_allow_html=True)
    column.caption(f"{fc['start']} – {fc['end']} · от активных клиентов ({fmt_int(total)})")


def forecast_chart(result: dict) -> None:
    # График: синие столбцы это факт, оранжевый столбец это прогноз по всем клиентам
    fc = result["forecast"]
    rows = [{"Месяц": h["label"], "Отток": round(h["share"] * 100, 1), "Тип": "Факт"} for h in result["history"]]
    rows.append({"Месяц": fc["label"], "Отток": round(fc["share"] * 100, 1), "Тип": "Прогноз"})
    base = alt.Chart(pd.DataFrame(rows)).encode(x=alt.X("Месяц:N", sort=None, title=None))
    bars = base.mark_bar().encode(
        y=alt.Y("Отток:Q", title="Ушло клиентов за месяц, % от активных"),
        color=alt.Color("Тип:N", scale=alt.Scale(domain=["Факт", "Прогноз"], range=[BLUE, RED]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["Месяц", "Отток", "Тип"],
    )
    labels = base.mark_text(dy=-6, fontSize=11).encode(y="Отток:Q", text="Отток:Q")
    st.altair_chart((bars + labels).properties(height=240))


def show_cards(summary: pd.DataFrame) -> None:
    # Две карточки справа от графика, одна под другой: активные клиенты и оценка потерь выручки.
    # Занимают половину правой колонки, чтобы не растягиваться
    column, _ = st.columns(2)
    column.markdown(kpi_card(fmt_int(int(summary["clients"].sum())), "активных клиентов", BLUE),
                    unsafe_allow_html=True)
    column.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    column.markdown(kpi_card(fmt_money(summary["loss"].sum()), "потеря выручки в месяц", PURPLE),
                    unsafe_allow_html=True)
    st.markdown("<div style='margin-top:14px;font-size:.875rem;opacity:.7;line-height:1.5'>"
                "Потеря выручки = сумма по клиентам<br>(вероятность оттока × траты клиента за месяц)</div>",
                unsafe_allow_html=True)


def show_groups(summary: pd.DataFrame) -> None:
    # Кольцо: сколько клиентов в каждой группе риска
    st.markdown("**Клиенты по группам риска**")
    st.caption("Сколько клиентов в каждой группе")
    by_group = summary.groupby("risk_group")["clients"].sum()
    total = int(by_group.sum())
    rows = [{"Группа": label, "Клиентов": int(by_group.get(key, 0)), "key": key} for key, label in GROUPS]
    df = pd.DataFrame(rows)
    colors = alt.Scale(domain=[label for _, label in GROUPS], range=[RISK_COLORS[key] for key, _ in GROUPS])
    ring = alt.Chart(df).mark_arc(innerRadius=50, outerRadius=80, stroke="#b9b5a6", strokeWidth=0.5).encode(
        theta=alt.Theta("Клиентов:Q", stack=True), color=alt.Color("Группа:N", scale=colors, legend=None),
        tooltip=["Группа", "Клиентов"])
    center = alt.Chart(pd.DataFrame({"t": [fmt_int(total)]})).mark_text(fontSize=24, fontWeight=500).encode(text="t:N")
    sub = alt.Chart(pd.DataFrame({"t": ["клиентов"]})).mark_text(fontSize=12, dy=20, color="gray").encode(text="t:N")
    st.altair_chart((ring + center + sub).properties(height=190, padding={"top": 10, "bottom": 10, "left": 10, "right": 10}))
    # Легенда узкая и по центру: ближе к кольцу и дальше от краёв карточки
    lines = ""
    for row in rows:
        share = row["Клиентов"] / total if total else 0
        count = f"{fmt_int(row['Клиентов'])} {plural(row['Клиентов'], 'клиент', 'клиента', 'клиентов')}"
        lines += (f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0;font-size:.875rem'>"
                  f"<span style='width:10px;height:10px;border-radius:2px;background:{RISK_COLORS[row['key']]};border:1px solid rgba(0,0,0,.15)'></span>"
                  f"<span style='flex:1'>{row['Группа'].replace(' риск', '')}</span>"
                  f"<span style='opacity:.7'>{count} · {fmt_pct(share)}</span></div>")
    st.markdown(f"<div style='max-width:280px;margin:0 auto'>{lines}</div>", unsafe_allow_html=True)


def show_signals(summary: pd.DataFrame) -> None:
    # Тепловая карта: какая доля клиентов каждой группы имеет каждый признак риска
    st.markdown("**Признаки риска**")
    st.caption("Какая доля группы имеет признак: чем темнее, тем чаще")
    pivot = summary.pivot_table(index="reason", columns="risk_group", values="clients", aggfunc="sum", fill_value=0)
    pivot = pivot.reindex(columns=[g for g, _ in GROUPS], fill_value=0)
    if pivot.empty:
        st.info("Нет клиентов для расчёта")
        return
    order = [r for r in REASONS if r in pivot.index]
    short = {"высокий": "Выс.", "средний": "Ср.", "низкий": "Низ."}
    rows = []
    for reason in order:
        for key, _ in GROUPS:
            group_total = max(int(pivot[key].sum()), 1)
            share = int(pivot.loc[reason, key]) / group_total
            rows.append({"Признак": reason.capitalize(), "Группа": short[key], "key": key,
                         "Доля": share, "Подпись": f"{share * 100:.0f}%", "Клиентов": int(pivot.loc[reason, key])})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Группа:N", sort=list(short.values()), title=None, axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("Признак:N", sort=[r.capitalize() for r in order], title=None, axis=alt.Axis(labelLimit=200)))
    cells = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color("key:N", scale=alt.Scale(domain=list(RISK_COLORS), range=list(RISK_COLORS.values())),
                        legend=None),
        opacity=alt.Opacity("Доля:Q", scale=alt.Scale(domain=[0, 0.7], range=[0.06, 0.85], clamp=True), legend=None),
        tooltip=["Признак", "Группа", "Подпись", "Клиентов"])
    text = base.mark_text(fontSize=12).encode(
        text="Подпись:N",
        color=alt.condition("datum.key == 'высокий' && datum['Доля'] > 0.2", alt.value("white"), alt.value("#1f1f1f")))
    st.altair_chart((cells + text).properties(height=34 * len(order) + 30))
    st.caption("В ячейке: сколько процентов клиентов группы с этим признаком.")


def waterfall_figure(data: dict, show_all: bool):
    # SHAP Waterfall из библиотеки shap: от среднего риска по файлу к риску клиента.
    # Значения в процентах. Английскую подпись «other features» заменяем на русскую
    import shap

    items = list(data["items"])
    # Поправка калибровки: чтобы итог на графике точно равнялся риску клиента
    if abs(data["other"]) >= 0.0005:
        items.append({"name": "Поправка калибровки: —", "delta": data["other"]})
    names, shown = [], []
    for item in items:
        name, _, value = item["name"].rpartition(": ")
        names.append(name or item["name"])
        shown.append(value or "—")
    explanation = shap.Explanation(
        values=np.array([i["delta"] * 100 for i in items]), base_values=data["base"] * 100,
        data=np.array(shown, dtype=object), feature_names=names)
    plt.close("all")
    max_display = len(items) + 1 if show_all else SHOW_TOP + 1
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    # У библиотеки график собран из нескольких наложенных осей, поэтому правим все
    axes = fig.axes
    main = max(axes, key=lambda a: len(a.patches))
    low, high = main.get_xlim()
    gap = (high - low) * 0.015
    for axis in axes:
        # Подписи у синих стрелок библиотека ставит слева от стрелки, и они налезают на названия признаков.
        # Переносим их вправо от стрелки: длина стрелки равна самому числу
        for text in axis.texts:
            number = text.get_text().replace("\u2212", "-")
            if text.get_ha() == "right" and re.fullmatch(r"-\d+(\.\d+)?", number):
                x, y = text.get_position()
                text.set_position((x + abs(float(number)) + 2 * gap, y))
                text.set_ha("left")
            text.set_fontsize(10)
        # Русская подпись вместо «N other features», шрифт поменьше, названия отодвинуты от оси
        labels = []
        for tick in axis.get_yticklabels():
            match = re.search(r"(\d+) other features?", tick.get_text())
            if match:
                n = int(match.group(1))
                labels.append(f"Ещё {n} {plural(n, 'признак', 'признака', 'признаков')}")
            else:
                labels.append(tick.get_text())
        if labels:
            axis.set_yticklabels(labels, fontsize=10)
        axis.tick_params(axis="y", pad=14)
        axis.tick_params(axis="x", labelsize=9)
        axis.set_xlim(low - (high - low) * 0.22, high)
        axis.set_xticks([t for t in axis.get_xticks() if 0 <= t <= 100])
    recolor_shap(fig)
    return fig


def recolor_shap(fig) -> None:
    # Красный и синий shap заменяем цветами палитры: стрелки, подписи и цифры внутри стрелок
    from matplotlib.colors import to_rgb

    def kind(color):
        # В разных версиях shap оттенки чуть отличаются, поэтому определяем по преобладающему каналу
        r, g, b = to_rgb(color)
        if r > 0.7 and g < 0.3 and b < 0.5:
            return "red"
        if b > 0.6 and b > r + 0.3:
            return "blue"
        return None

    for axis in fig.axes:
        blue_bars = []
        for patch in axis.patches:
            k = kind(patch.get_facecolor()[:3])
            if k:
                patch.set_facecolor(RED if k == "red" else BLUE)
                patch.set_edgecolor(RED if k == "red" else BLUE)
                if k == "blue":
                    ys = patch.get_path().vertices[:, 1]
                    blue_bars.append((ys.min(), ys.max()))
        for text in axis.texts:
            k = kind(text.get_color())
            if k:
                text.set_color(RED if k == "red" else "#5b7fa3")
            elif text.get_ha() == "center" and any(lo <= text.get_position()[1] <= hi for lo, hi in blue_bars):
                text.set_color("#29100C")   # число внутри светло-голубой стрелки


def client_card(data: dict, client_id: str, height: int) -> str:
    # Карточка клиента справа от графика: кто это, какая у него группа, вероятность и что делать.
    # Цветом группы выделено только слово группы риска; содержимое по центру по высоте
    group = data["risk_group"].capitalize()
    ink = BADGES.get(group, ("#eee", "#333"))[1]
    action = data["action"] or "Особых действий не требуется"
    rows = [("Группа риска", f"<span style='color:{ink};font-weight:600'>{html.escape(group)}</span>"),
            ("Вероятность оттока", fmt_pct(data["total"])),
            ("Основной признак", html.escape(data["reason"].capitalize()))]
    lines = "".join(f"<div style='display:flex;justify-content:space-between;padding:5px 0;font-size:.9rem'>"
                    f"<span style='opacity:.7'>{k}</span><span>{v}</span></div>" for k, v in rows)
    return (f"<div style='min-height:{height}px;display:flex;flex-direction:column;"
            f"justify-content:center'>"
            f"<div style='text-align:center;margin-bottom:22px'>"
            f"<div style='font-size:.85rem;opacity:.7'>Клиент</div>"
            f"<div style='font-size:1rem;font-weight:600'>{html.escape(client_id)}</div></div>{lines}"
            f"<div style='background:{BADGES.get(group, ('#eee', '#333'))[0]};color:{ink};border-radius:8px;padding:10px 14px;margin-top:12px'>"
            f"<div style='font-size:.85rem'>Рекомендации</div>"
            f"<div style='font-size:.9rem;font-weight:600'>{html.escape(action)}</div></div></div>")


def show_explain(run_key: float, run_id: int) -> None:
    # Что повлияло на риск клиента. Сверху поле для ID (ID можно взять кликом по строке таблицы) и галочка,
    # ниже в ряд одной высоты: график и справа от него карточка клиента с рекомендацией
    st.markdown("<div style='font-size:1.4rem;font-weight:600;margin-top:1.5rem'>Что повлияло на риск клиента</div>",
                unsafe_allow_html=True)
    st.caption("Введите ID клиента")
    column, _ = st.columns(2)
    with column:
        client_id = st.text_input("ID клиента", key="explain_id", placeholder="Например, c000650",
                                  label_visibility="collapsed").strip()
        if not client_id:
            return
        data = fetch_explain(run_key, run_id, client_id)
        if "error" in data:
            st.warning(data["error"])
            return
        show_all = st.checkbox("Показать все признаки", key="explain_all")

    # Высота обеих карточек зависит от числа строк на графике
    total_rows = len(data["items"]) + (1 if abs(data["other"]) >= 0.0005 else 0)
    rows_shown = total_rows if show_all else min(total_rows, SHOW_TOP + 1)
    height = 110 + 31 * rows_shown
    chart, card, _ = st.columns([2, 1, 1])
    with chart.container(border=True, height=height):
        st.markdown("<div style='font-size:.85rem;opacity:.7;text-align:center'>SHAP Waterfall</div>",
                    unsafe_allow_html=True)
        fig = waterfall_figure(data, show_all)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with card.container(border=True, height=height):
        st.markdown(client_card(data, client_id, height - 70), unsafe_allow_html=True)


def pick_columns(table: pd.DataFrame) -> pd.DataFrame:
    # Какие колонки показываем в таблице и в каком порядке. «Что сделать» здесь нет: рекомендация
    # показывается под объяснением риска выбранного клиента
    first = ["ID клиента", "Вероятность оттока, %", "Группа риска", "Тип клиента", "Дней с последней покупки"]
    orders = [c for c in table.columns if c.startswith("Покупок за") and "предыдущие" not in c]
    amount = [c for c in table.columns if c.startswith("Сумма за")]
    return table[first + orders + amount + ["Основной признак риска"]]


def result_reasons(result: dict) -> list:
    # Какие признаки риска вообще встречаются в этом расчёте
    return sorted({row["reason"] for row in result["summary"]})


def reset_filters() -> None:
    # Возвращает все фильтры таблицы в положение по умолчанию
    for key in ("f_group", "f_type", "f_reason"):
        st.session_state[key] = "Все"
    st.session_state["f_query"] = ""


def show_clients(result: dict) -> None:
    # Таблица клиентов: отбор по группе, типу, признаку и ID, листание по страницам, скачивание
    st.subheader("Клиенты")
    st.caption("Нажмите на строку, и ниже появится объяснение риска клиента")
    reasons = [r for r in REASONS if r in set(result_reasons(result))]
    c1, c2, c3, c4 = st.columns(4)
    group_label = c1.selectbox("Группа риска", ["Все"] + [label for _, label in GROUPS], key="f_group")
    type_label = c2.selectbox("Тип клиента", ["Все", "Новый", "Ценный", "Обычный"], key="f_type",
                              help="Новый: первый заказ не раньше 90 дней назад. Ценный: верхние 20% активных "
                                   "клиентов по сумме покупок за 90 дней. Остальные: обычные.")
    reason_label = c3.selectbox("Признак риска", ["Все"] + [r.capitalize() for r in reasons], key="f_reason")
    query = c4.text_input("Поиск по ID клиента", key="f_query")
    st.button("Сбросить фильтры", on_click=reset_filters)

    client_type = None if type_label == "Все" else type_label.lower()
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

    table = pick_columns(pd.DataFrame(data["rows"]))
    styled = table.style.map(badge_style, subset=["Группа риска"]).format({"Вероятность оттока, %": "{:.1f}"})
    event = st.dataframe(styled, hide_index=True,
                         on_select="rerun", selection_mode="single-row", key="clients_table")
    st.caption(f"Найдено клиентов: {fmt_int(data['total'])}. Страница {min(page, pages)} из {pages}.")
    if pages > 1:
        st.number_input("Страница", min_value=1, max_value=pages, step=1, key="table_page")

    # Скачивание: все клиенты запуска и, если стоят фильтры, только выбранные
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Скачать всё", data=fetch_csv(run_key, run_id, (None,) * 4),
                       file_name=f"churn_run_{run_id}.csv", mime="text/csv")
    if any(filters):
        d2.download_button("Скачать по фильтрам", data=fetch_csv(run_key, run_id, filters),
                           file_name=f"churn_run_{run_id}_selected.csv", mime="text/csv")

    # Клик по строке подставляет ID клиента в поле ниже. Применяем клик один раз,
    # чтобы он не перебивал то, что человек ввёл сам
    ids = list(table["ID клиента"])
    rows = event.selection.rows
    picked = ids[rows[0]] if rows else None
    if picked != st.session_state.get("table_pick"):
        st.session_state["table_pick"] = picked
        if picked:
            st.session_state["explain_id"] = picked
    st.session_state.setdefault("explain_id", ids[0])


def show_result(result: dict) -> None:
    info = result["info"]
    summary = pd.DataFrame(result["summary"])
    st.subheader("Результаты")
    st.caption(f"Прогноз и список клиентов на {result['forecast']['label']} · "
               f"по данным {info['date_min']} – {info['date_max']}")
    # Предупреждение показываем, только если часть строк отброшена
    if info["dropped"] > 0:
        st.warning(f"Не учтено {fmt_int(info['dropped'])} строк с ошибками в данных "
                   f"(пустые значения, отрицательные суммы или дубликаты)")

    left, right = st.columns(2)
    with left.container(border=True, height=CARD_HEIGHT):
        show_forecast(st, result, summary)
        forecast_chart(result)
    with right:
        show_cards(summary)

    left, right = st.columns(2)
    with left.container(border=True, height=CARD_HEIGHT):
        show_groups(summary)
    with right.container(border=True, height=CARD_HEIGHT):
        show_signals(summary)

    show_clients(result)
    show_explain(st.session_state["result_key"], result["run_id"])


def page_main() -> None:
    upload_block()
    if "result" in st.session_state:
        show_result(st.session_state["result"])


# ---------- О модели ----------

def curve(data: pd.DataFrame, x: str, y: str, diagonal: bool = True) -> alt.Chart:
    # Линия качества модели; пунктир по диагонали показывает «как наугад»
    line = alt.Chart(data).mark_line(color=BLUE).encode(
        x=alt.X(f"{x}:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y(f"{y}:Q", scale=alt.Scale(domain=[0, 1])))
    if not diagonal:
        return line.properties(height=240)
    ref = pd.DataFrame({x: [0, 1], y: [0, 1]})
    dash = alt.Chart(ref).mark_line(color="gray", strokeDash=[4, 4]).encode(x=f"{x}:Q", y=f"{y}:Q")
    return (dash + line).properties(height=240)


def beeswarm_chart(swarm: list) -> alt.Chart:
    # Каждая точка это клиент. Правее значит риск выше, цвет показывает, большое ли значение признака
    rng = np.random.default_rng(0)
    rows = [{"Признак": s["name"], "Вклад": v, "Значение": rank, "сдвиг": rng.uniform(-1, 1)}
            for s in swarm for v, rank in s["points"]]
    return alt.Chart(pd.DataFrame(rows)).mark_circle(size=26, opacity=0.8).encode(
        x=alt.X("Вклад:Q", title="Вклад в прогноз (правее — риск выше)"),
        y=alt.Y("Признак:N", sort=[s["name"] for s in swarm], title=None, axis=alt.Axis(labelLimit=260)),
        yOffset=alt.YOffset("сдвиг:Q"),
        color=alt.Color("Значение:Q", scale=alt.Scale(range=[BLUE, RED]), legend=None),
    ).properties(height=260)


def confusion_html(cm: dict) -> str:
    # Матрица ошибок цветной сеткой 2 на 2: светлое это верные ответы системы, жёлтое ложные тревоги,
    # красное пропущенные уходящие клиенты
    total = max(cm["tp"] + cm["fp"] + cm["fn"] + cm["tn"], 1)
    cells = [("Найдены", cm["tp"], "#E5E3DA", "#29100C"), ("Пропущены", cm["fn"], "#f0d9db", "#7A1220"),
             ("Ложные тревоги", cm["fp"], "#F5EFC6", "#53461C"), ("Верно остались", cm["tn"], "#E5E3DA", "#29100C")]
    head = "display:flex;align-items:center;justify-content:center;text-align:center;opacity:.7;font-size:.85rem"
    grid = ["<div></div>", f"<div style='{head}'>Система: уйдёт</div>", f"<div style='{head}'>Система: останется</div>"]
    for i, (label, value, back, ink) in enumerate(cells):
        if i % 2 == 0:
            grid.append(f"<div style='{head};justify-content:flex-start;text-align:left'>"
                        f"{'Ушёл по факту' if i == 0 else 'Остался по факту'}</div>")
        grid.append(f"<div style='background:{back};color:{ink};border-radius:8px;padding:14px 8px;text-align:center'>"
                    f"<div style='font-size:1.7rem;font-weight:600;line-height:1.2'>{fmt_int(value)}</div>"
                    f"<div style='font-size:.85rem'>{label} · {fmt_pct(value / total)}</div></div>")
    return ("<div style='display:grid;grid-template-columns:110px 1fr 1fr;gap:8px;align-items:stretch'>"
            + "".join(grid) + "</div>")


def model_card(column, title: str, caption: str):
    # Карточка одинаковой высоты: название, пояснение, затем содержимое
    box = column.container(border=True, height=MODEL_CARD_HEIGHT)
    box.markdown(f"**{title}**")
    box.caption(caption)
    return box


def page_model() -> None:
    resp = call("GET", "/model")
    if resp.status_code == 503:
        # Модель ещё не обучена
        st.warning(error_text(resp))
        return
    if not resp.ok:
        st.error("Не удалось загрузить сведения о модели")
        return
    m = resp.json()
    st.caption(f"{m['name']} · обучена {m['trained_at']}")
    st.caption(m["note"])
    # Метрики на карточках
    for column, row in zip(st.columns(len(m["rows"])), m["rows"]):
        with column.container(border=True):
            st.metric(row["metric"].split(" (")[0], row["value"], help=row["meaning"])
    if not m["importance"]["items"]:
        st.info("Остальные сведения появятся после переобучения модели: python -m churn.cli train --data <файл>")
        return

    st.subheader("Качество на тесте")
    c1, c2 = st.columns(2)
    roc = pd.DataFrame(m["roc"]).rename(columns={"fpr": "Ложные тревоги", "tpr": "Найдено уходящих"})
    model_card(c1, "ROC-кривая",
               "Чем выше линия над пунктиром, тем лучше модель отличает уходящих от остальных.").altair_chart(
        curve(roc, "Ложные тревоги", "Найдено уходящих"))
    pr = pd.DataFrame(m["pr"]).rename(columns={"recall": "Найдено уходящих", "precision": "Точность"})
    model_card(c2, "Точность и полнота",
               "Показывает, как падает точность, когда мы хотим найти больше уходящих клиентов.").altair_chart(
        curve(pr, "Найдено уходящих", "Точность", diagonal=False))
    c3, c4 = st.columns(2)
    cal = pd.DataFrame(m["calibration"]).rename(columns={"predicted": "Предсказано", "actual": "Фактически"})
    model_card(c3, "Калибровка",
               "Десять групп клиентов от самых надёжных к самым рискованным. Точки на пунктире означают, "
               "что 30% в прогнозе это правда около 30% ушедших.").altair_chart(
        curve(cal, "Предсказано", "Фактически") + alt.Chart(cal).mark_point(
            color=BLUE, filled=True).encode(x="Предсказано:Q", y="Фактически:Q"))
    cm = m["confusion"]
    box = model_card(c4, "Матрица ошибок", f"Порог {cm['threshold']:.0%}, тестовые клиенты. Ложные тревоги: "
                                           f"клиент остался, хотя система предупреждала.")
    box.markdown("<div style='height:24px'></div>" + confusion_html(cm), unsafe_allow_html=True)

    st.subheader("Что влияет на отток")
    left, right = st.columns(2)
    imp = pd.DataFrame(m["importance"]["items"])
    imp["Доля, %"] = (imp["share"] * 100).round(1)
    imp["Признак"] = imp["name"]
    model_card(left, f"Важность признаков ({m['importance']['method']})",
               "Средний вклад признака в прогноз по всем клиентам.").altair_chart(
        alt.Chart(imp).mark_bar(color=BLUE).encode(
            y=alt.Y("Признак:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("Доля, %:Q", title="Вклад в прогноз, %"), tooltip=["Признак", "Доля, %"]).properties(height=260))
    box = model_card(right, "Как значение двигает риск", "Красное — большое значение признака, синее — малое.")
    if m["beeswarm"]:
        box.altair_chart(beeswarm_chart(m["beeswarm"]))
    else:
        box.info("График появится после переобучения модели на деревьях.")


# ---------- История запусков ----------

def page_history() -> None:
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
    styled = table.style
    for column, (bg, fg) in zip(["Высокий риск", "Средний риск", "Низкий риск"], BADGES.values()):
        styled = styled.map(lambda _, bg=bg, fg=fg: f"background-color:{bg};color:{fg}", subset=[column])
    event = st.dataframe(styled, hide_index=True, on_select="rerun", selection_mode="single-row")

    rows = event.selection.rows
    if not rows:
        st.caption("Выберите запуск в таблице, чтобы открыть его или скачать список")
        return
    run = runs[rows[0]]
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Открыть"):
        resp = call("GET", f"/runs/{run['id']}")
        if resp.ok:
            open_result(resp.json())
            st.rerun()
        st.error(error_text(resp))
    csv_resp = call("GET", f"/runs/{run['id']}/download")
    if csv_resp.ok:
        b2.download_button("Скачать", data=csv_resp.content, file_name=f"churn_run_{run['id']}.csv", mime="text/csv")
    else:
        st.error("Файл этого запуска недоступен")


# ---------- Каркас ----------

def go(page: str) -> None:
    # Переход на другую страницу
    st.session_state["page"] = page
    st.rerun()


def app_screen() -> None:
    # Шапка: заголовок и меню. Из меню открываются «О модели» и «История запусков»
    page = st.session_state.get("page", "main")
    _, middle, right = st.columns([1, 4, 1])
    middle.markdown("<div style='text-align:center;font-size:1.75rem;font-weight:600'>Прогноз оттока клиентов</div>",
                    unsafe_allow_html=True)
    with right.popover("☰ Меню"):
        st.caption(f"Вы вошли как {st.session_state['username']}")
        if st.button("О модели"):
            go("model")
        if st.button("История запусков"):
            go("history")
        if st.button("Выйти"):
            st.session_state.clear()
            st.rerun()

    if page == "main":
        page_main()
        return
    if page == "model":
        back, name, _ = st.columns([1, 4, 1])
        if back.button("← Назад"):
            go("main")
        name.markdown("<div style='text-align:center;font-size:1.25rem;font-weight:600;padding-top:6px'>О модели</div>",
                      unsafe_allow_html=True)
        page_model()
        return
    back, name, _ = st.columns([1, 4, 1])
    if back.button("← Назад"):
        go("main")
    name.markdown("<div style='text-align:center;font-size:1.25rem;font-weight:600;padding-top:6px'>История запусков</div>",
                  unsafe_allow_html=True)
    page_history()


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