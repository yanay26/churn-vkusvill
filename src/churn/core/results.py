# Сводка и выгрузка результатов скоринга
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from churn.core.recommend import rule_action
from churn.core.scoring import RISK_ORDER
from churn.core.train import evaluate, shap_explainer, shap_values

# Понятные названия признаков модели для вкладки «О модели»
FEATURE_LABELS = {
    "n_orders_total": "Всего заказов",
    "tenure_days": "Дней с первого заказа",
    "days_since_last": "Дней с последнего заказа",
    "orders_per_month": "Заказов в месяц за всё время",
    "n_orders_recent": "Заказов за последние 90 дней",
    "n_orders_prev": "Заказов за предыдущие 90 дней",
    "orders_change": "Изменение частоты заказов",
    "avg_check_recent": "Средний чек за 90 дней",
    "avg_check_prev": "Средний чек за предыдущие 90 дней",
    "check_change": "Изменение среднего чека",
    "total_amount": "Общая сумма покупок",
    "mean_gap_days": "Средний интервал между заказами",
    "std_gap_days": "Разброс интервалов между заказами",
    "recency_ratio": "Сколько обычных интервалов прошло без заказа",
    "share_delivery_recent": "Доля доставки в заказах",
    "share_express_recent": "Доля экспресса в заказах",
    "activity_level": "Уровень активности",
    "month_sin": "Сезонность (месяц)",
    "month_cos": "Сезонность (месяц), вторая часть",
    "days_to_holiday": "Дней до ближайшего праздника",
}

MONTHS_SHORT = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]
MONTHS_FULL = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
               "сентябрь", "октябрь", "ноябрь", "декабрь"]


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    # Сколько клиентов в каждой группе риска, их доля и средняя вероятность оттока
    total = max(len(scored), 1)
    g = scored.groupby("risk_group")["churn_proba"].agg(["size", "mean"]).reindex(RISK_ORDER).fillna(0)
    return pd.DataFrame(
        {
            "risk_group": RISK_ORDER,
            "clients": g["size"].astype(int).to_numpy(),
            "share": (g["size"] / total).to_numpy(),
            "mean_proba": g["mean"].round(3).to_numpy(),
        }
    )


def to_csv_bytes(scored: pd.DataFrame) -> bytes:
    # CSV, который Excel открывает без проблем: разделитель «;», запятая в дробных числах,
    # кодировка UTF-8 с BOM (иначе русский текст может превратиться в кракозябры)
    buf = io.StringIO()
    scored.to_csv(buf, index=False, sep=";", decimal=",")
    return buf.getvalue().encode("utf-8-sig")


def to_records(df: pd.DataFrame) -> list:
    # Таблица в список словарей, чтобы её можно было отдать как JSON
    return json.loads(df.to_json(orient="records", force_ascii=False))


def group_counts(scored: pd.DataFrame) -> dict:
    # Данные для карточек: всего активных клиентов и по каждой группе число и доля
    total = len(scored)
    groups = {}
    for g in RISK_ORDER:
        n = int((scored["risk_group"] == g).sum())
        groups[g] = {"clients": n, "share": n / total if total else 0.0}
    return {"total": total, "groups": groups}


def display_table(scored: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    # Таблица в том виде, как её видит аналитик: русские названия, проценты, целые числа
    w = cfg["active_window_days"]
    # Для низкого риска действие не предлагаем
    action = scored["reason"].map(rule_action).where(scored["risk_group"] != "низкий", "—")
    out = pd.DataFrame({
        "ID клиента": scored["client_id"],
        "Вероятность оттока, %": (scored["churn_proba"] * 100).round(1),
        "Группа риска": scored["risk_group"].str.capitalize(),
        "Тип клиента": scored["client_type"].str.capitalize(),
        "Округ": scored["district"],
        "Основной канал": scored["channel_kind"].str.capitalize(),
        "Основной признак риска": scored["reason"].str.capitalize(),
        "Что сделать": action,
        "Дней с последней покупки": scored["days_since_last"].round().astype(int),
        f"Покупок за {w} дней": scored["n_orders_recent"].astype(int),
        f"Покупок за предыдущие {w} дней": scored["n_orders_prev"].astype(int),
        "Средний чек": scored["avg_check_recent"].round(0).astype(int),
        f"Сумма за {w} дней": scored["sum_recent"].round(0).astype(int),
    })
    return out.reset_index(drop=True)


def summary_cube(scored: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    # Сводка для экрана: по каждому сочетанию «тип клиента, группа риска, признак» число клиентов,
    # сумма вероятностей оттока и оценка потерь выручки за месяц (вероятность x траты клиента за месяц).
    # Из неё экран сам считает карточки и прогноз для любого типа клиента, не запрашивая сервер заново
    monthly = scored["sum_recent"] * 30 / cfg["active_window_days"]
    cube = (scored.assign(loss=scored["churn_proba"] * monthly)
            .groupby(["client_type", "risk_group", "reason"])
            .agg(clients=("churn_proba", "size"), proba_sum=("churn_proba", "sum"), loss=("loss", "sum"))
            .reset_index())
    cube["proba_sum"] = cube["proba_sum"].round(3)
    cube["loss"] = cube["loss"].round(0)
    return cube


# К какой группе относится признак на графике «что влияет на отток»
FEATURE_GROUPS = {
    "days_since_last": "давность", "mean_gap_days": "давность", "std_gap_days": "давность",
    "recency_ratio": "давность", "tenure_days": "давность", "days_to_holiday": "давность",
    "n_orders_total": "частота", "orders_per_month": "частота", "n_orders_recent": "частота",
    "n_orders_prev": "частота", "orders_change": "частота", "activity_level": "частота",
    "avg_check_recent": "чек и траты", "avg_check_prev": "чек и траты", "check_change": "чек и траты",
    "total_amount": "чек и траты",
    "share_delivery_recent": "поведение", "share_express_recent": "поведение",
    "month_sin": "поведение", "month_cos": "поведение",
}

# Признаки для матрицы корреляций: колонка таблицы клиентов и подпись
CORR_COLUMNS = [("days_since_last", "Дней с покупки"), ("n_orders_recent", "Покупок за 90 дн."),
                ("avg_check_recent", "Средний чек"), ("sum_recent", "Сумма за 90 дн."),
                ("share_delivery_recent", "Доля доставки"), ("churn_proba", "Вероятность оттока")]


def importance_blocks(bundle: dict, top: int = 8) -> list:
    # Важность признаков для главного экрана: название, доля, группа. Пусто, если модель обучена по старой схеме
    items = (bundle.get("importance") or {}).get("items") or []
    return [{"name": FEATURE_LABELS.get(r["feature"], r["feature"]), "share": round(float(r["share"]), 4),
             "group": FEATURE_GROUPS.get(r["feature"], "поведение")} for r in items[:top]]


def analysis(scored: pd.DataFrame) -> dict:
    # Анализ клиентов запуска: средняя вероятность оттока по сегментам и корреляции признаков
    def rows(col):
        g = scored.groupby(col)["churn_proba"].agg(["size", "mean"]).reset_index()
        return [{"label": str(r[col]), "count": int(r["size"]), "mean_p": round(float(r["mean"]), 4)} for _, r in g.iterrows()]

    segments = []
    ct = rows("client_type")
    segments.append({"name": "Тип клиента", "rows": [{**r, "label": r["label"].capitalize()} for r in ct]})
    ch = rows("channel_kind")
    segments.append({"name": "Канал заказа", "rows": [{**r, "label": r["label"].capitalize()} for r in ch]})
    dist = [r for r in rows("district") if r["label"] != "Не определён"]
    if dist:
        order = ["ЦАО", "САО", "СВАО", "ВАО", "ЮВАО", "ЮАО", "ЮЗАО", "ЗАО", "СЗАО", "Зеленоград", "Новая Москва"]
        dist.sort(key=lambda r: order.index(r["label"]) if r["label"] in order else 99)
        segments.append({"name": "Округ Москвы", "rows": dist})

    cols = [(c, n) for c, n in CORR_COLUMNS if c in scored.columns]
    corr = scored[[c for c, _ in cols]].astype(float).corr().fillna(0.0)
    return {"segments": segments,
            "corr": {"names": [n for _, n in cols], "values": corr.round(2).values.tolist()}}


def filter_scored(scored: pd.DataFrame, client_type=None, risk_group=None, reason=None, q=None) -> pd.DataFrame:
    # Отбор клиентов для таблицы и скачивания. Пустое условие означает «все»
    mask = pd.Series(True, index=scored.index)
    if client_type:
        mask &= scored["client_type"] == client_type
    if risk_group:
        mask &= scored["risk_group"] == risk_group
    if reason:
        mask &= scored["reason"] == reason
    if q:
        mask &= scored["client_id"].astype(str).str.contains(q.strip(), case=False, regex=False)
    return scored[mask]


def forecast_next_period(scored: pd.DataFrame, cfg: dict, cutoff) -> dict:
    # Прогноз на ближайший период длиной horizon_days: ожидаемый отток = сумма вероятностей всех клиентов
    h = cfg["horizon_days"]
    start = pd.Timestamp(cutoff)
    end = start + pd.Timedelta(days=h - 1)
    # Если период начинается с 1-го числа, называем его месяцем, иначе просто «30 дней с даты»
    label = f"{MONTHS_FULL[start.month - 1]} {start.year}" if start.day == 1 else f"{h} дней с {start:%d.%m.%Y}"
    total = len(scored)
    expected = float(scored["churn_proba"].sum())
    return {
        "label": label,
        "start": start.strftime("%d.%m.%Y"),
        "end": end.strftime("%d.%m.%Y"),
        "expected": expected,
        "total": total,
        "share": expected / total if total else 0.0,
    }


def monthly_churn(orders: pd.DataFrame, cfg: dict, cutoff, months: int = 12) -> list:
    # Фактический отток по месяцам. На 1-е число каждого месяца берём активных клиентов
    # (был заказ за последние active_window_days) и смотрим, кто не вернулся за horizon_days.
    # Месяцы, у которых будущее ещё не наступило, не считаем
    w, h = cfg["active_window_days"], cfg["horizon_days"]
    ok = orders[orders["status"].isin(cfg["ok_statuses"])]
    dt, ids = ok["order_dt"], ok["client_id"]
    # Даты без времени суток: иначе первое число последнего месяца (00:00) оказывалось позже границы и месяц терялся
    starts = pd.date_range((dt.min() + pd.Timedelta(days=w)).normalize(), pd.Timestamp(cutoff).normalize() - pd.Timedelta(days=h), freq="MS")
    result = []
    for d in starts[-months:]:
        active = set(ids[(dt >= d - pd.Timedelta(days=w)) & (dt < d)])
        if not active:
            continue
        came_back = set(ids[(dt >= d) & (dt < d + pd.Timedelta(days=h))])
        result.append({
            "label": f"{MONTHS_SHORT[d.month - 1]} {str(d.year)[2:]}",
            "clients": len(active),
            "share": len(active - came_back) / len(active),
        })
    return result


def _thin(df: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    # Оставляем не больше n точек кривой, чтобы не гонять по сети тысячи значений
    if len(df) <= n:
        return df
    return df.iloc[np.linspace(0, len(df) - 1, n).astype(int)]


MODEL_TITLES = {"CatBoost": "CatBoost", "RandomForest": "Random Forest", "LogisticRegression": "Logistic Regression"}


def model_quality(bundle: dict, cfg: dict) -> dict:
    # Всё для вкладки «О модели». Три модели сравниваются на одной и той же тестовой части
    # при пороге, который каждая из них получила на валидации (лучший F1). Прогнозы лежат в bundle,
    # поэтому переобучать модель ради вкладки не нужно
    y = np.asarray(bundle["y_test"])
    used = bundle["name"]
    models = []
    for name, c in bundle["compare"].items():
        p, thr = np.asarray(c["p"], dtype=float), float(c["thr"])
        m = evaluate(y, p, thr)
        tn, fp, fn, tp = confusion_matrix(y, p >= thr).ravel()
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        models.append({
            "key": name, "title": MODEL_TITLES.get(name, name), "used": name == used,
            "metrics": {k: round(float(m[k]), 4) for k in ("pr_auc", "roc_auc", "precision", "recall", "f1")},
            "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "threshold": round(thr, 4)},
            "roc": _thin(pd.DataFrame({"x": fpr, "y": tpr})).round(4).to_dict("records"),
            "pr": _thin(pd.DataFrame({"x": rec, "y": prec})).round(4).to_dict("records"),
        })
    models.sort(key=lambda r: (not r["used"], -r["metrics"]["pr_auc"]))

    # Калибровка рабочей модели: по десяти группам клиентов сравниваем среднюю вероятность и фактическую долю ушедших
    p_cal = np.asarray(bundle["p_test"], dtype=float)
    groups = pd.qcut(pd.Series(p_cal).rank(method="first"), 10, labels=False)
    calib = pd.DataFrame({"predicted": p_cal, "actual": y}).groupby(groups.to_numpy()).mean().reset_index(drop=True)
    brier = float(np.mean((p_cal - y) ** 2))

    importance = bundle.get("importance") or {"method": "", "items": [], "beeswarm": []}
    swarm = [{"name": FEATURE_LABELS.get(s["feature"], s["feature"]), "points": s["points"]}
             for s in importance.get("beeswarm", [])]
    return {
        "models": models,
        "test_size": int(len(y)),
        "test_churned": int(y.sum()),
        "churn_rate": round(float(y.mean()), 4),
        "calibration": calib.round(4).to_dict("records"),
        "brier": round(brier, 4),
        "beeswarm": swarm,
    }


# Объяснитель SHAP строится долго, поэтому держим его в памяти, пока работает сервер
_EXPLAINERS: dict = {}


def _fmt_value(x: float) -> str:
    # 42.0 -> «42», 0.4567 -> «0,46»
    return f"{x:.0f}" if abs(x - round(x)) < 0.005 or abs(x) >= 100 else f"{x:.2f}".replace(".", ",")


def explain_client(bundle: dict, client: pd.DataFrame, base: float) -> dict:
    # Почему у клиента такой риск. SHAP считается на модели до калибровки, поэтому вклады пересчитываем
    # пропорционально так, чтобы сумма вкладов равнялась разнице между вероятностью клиента и средней
    # вероятностью по файлу (base). Показываем пять самых сильных признаков, остальные сводим в одну строку
    if "base" not in bundle:
        raise ValueError("Модель обучена по старой схеме. Выполните: python -m churn.cli train --data <файл>")
    if bundle["name"] not in ("RandomForest", "CatBoost"):
        raise ValueError("Объяснение по клиенту доступно для моделей на деревьях")
    features = bundle["features"]
    if any(f not in client.columns for f in features):
        raise ValueError("Для этого запуска нет данных для объяснения")
    x = client[features].astype(float).reset_index(drop=True)

    key = bundle["trained_at"]
    if key not in _EXPLAINERS:
        _EXPLAINERS[key] = shap_explainer(bundle["base"])
    raw = shap_values(_EXPLAINERS[key], x)[0]

    proba = float(client["churn_proba"].iloc[0])
    shift = proba - base
    total = raw.sum()
    # Если пересчёт получается слишком резким (SHAP и калибровка сильно расходятся), вклады не трогаем,
    # а разницу уносит строка «Остальные признаки»
    ratio = shift / total if abs(total) > 1e-6 else 0.0
    # Нормальный пересчёт: SHAP и калибровка в одну сторону. SHAP у CatBoost считается в логарифмах шансов,
    # поэтому отношение может быть далеко от единицы, и это не ошибка
    if ratio >= 0.02:
        scale = ratio
    else:
        # SHAP и калибровка расходятся: вклады ужимаем, чтобы ни один не выходил за пределы шкалы вероятности
        scale = min(1.0, 0.5 / max(float(np.abs(raw).max()), 1e-9))
    contrib = raw * scale

    order = np.argsort(-np.abs(contrib))
    items = [{"name": f"{FEATURE_LABELS.get(features[i], features[i])}: {_fmt_value(float(x.iloc[0, i]))}",
              "delta": round(float(contrib[i]), 4)} for i in order]
    # Поправка калибровки: то, чего не хватает, чтобы сумма всех вкладов точно равнялась итогу
    other = round(shift - sum(r["delta"] for r in items), 4)
    return {"base": round(base, 4), "total": round(proba, 4), "items": items, "other": other}