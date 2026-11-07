# Сводка и выгрузка результатов скоринга
from __future__ import annotations

import io

import pandas as pd

from churn.core.scoring import RISK_ORDER
from churn.core.train import evaluate

# Порядок причин риска на графике, «другое» всегда последняя
REASON_ORDER = ["давно не покупал", "снизил частоту", "снизил средний чек", "снизил сумму",
                "редко покупает", "другое"]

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
    out = pd.DataFrame({
        "ID клиента": scored["client_id"],
        "Вероятность оттока, %": (scored["churn_proba"] * 100).round(1),
        "Группа риска": scored["risk_group"].str.capitalize(),
        "Тип клиента": scored["client_type"].str.capitalize(),
        "Дней с последней покупки": scored["days_since_last"].astype(int),
        f"Покупок за {w} дней": scored["n_orders_recent"].astype(int),
        f"Покупок за предыдущие {w} дней": scored["n_orders_prev"].astype(int),
        "Средний чек": scored["avg_check_recent"].round(0).astype(int),
        f"Сумма за {w} дней": scored["sum_recent"].round(0).astype(int),
        "Основной признак риска": scored["reason"].str.capitalize(),
        "Что сделать": scored["reason"].map(cfg["actions"]).fillna(""),
    })
    return out.reset_index(drop=True)


def summary_cube(scored: pd.DataFrame) -> pd.DataFrame:
    # Сводка для экрана: по каждому сочетанию «тип клиента, группа риска, признак» число клиентов
    # и сумма вероятностей оттока. Из неё экран сам считает карточки, кольцо и ожидаемый отток
    # для любого типа клиента, не запрашивая сервер заново
    cube = (scored.groupby(["client_type", "risk_group", "reason"])["churn_proba"]
            .agg(clients="size", proba_sum="sum").reset_index())
    cube["proba_sum"] = cube["proba_sum"].round(3)
    return cube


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
    starts = pd.date_range(dt.min() + pd.Timedelta(days=w), pd.Timestamp(cutoff) - pd.Timedelta(days=h), freq="MS")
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


def _pct(x: float) -> str:
    # 0.494 -> «49,4%»
    return f"{x * 100:.1f}%".replace(".", ",")


def _num(x: float) -> str:
    # 0.8123 -> «0,81»
    return f"{x:.2f}".replace(".", ",")


def model_quality(bundle: dict, cfg: dict) -> dict:
    # Метрики модели на тестовом периоде для вкладки «О модели», с пояснениями простыми словами.
    # Считаются по сохранённым прогнозам при пороге «средний риск», поэтому
    # при смене порога в конфиге переобучать модель не нужно
    thr = cfg["risk"]["medium_threshold"]
    m = evaluate(bundle["y_test"], bundle["p_test"], thr)
    rows = [
        {"metric": "Precision (точность)", "value": _pct(m["precision"]),
         "meaning": f"Из клиентов, которых система относит к среднему и высокому риску, "
                    f"реально уходят {m['precision']:.0%}"},
        {"metric": "Recall (полнота)", "value": _pct(m["recall"]),
         "meaning": f"Система находит {m['recall']:.0%} всех клиентов, которые действительно уходят; "
                    f"остальных она пропускает"},
        {"metric": "F1-score", "value": _num(m["f1"]),
         "meaning": "Общий баланс точности и полноты по шкале от 0 до 1: чем ближе к 1, тем лучше"},
        {"metric": "ROC-AUC", "value": _num(m["roc_auc"]),
         "meaning": "Насколько хорошо модель отличает уходящих клиентов от остальных: "
                    "0,5 — как случайный выбор, 1 — идеально"},
    ]
    note = f"Показатели посчитаны для клиентов с вероятностью оттока от {thr:.0%} (средний и высокий риск)"
    return {"note": note, "rows": rows}