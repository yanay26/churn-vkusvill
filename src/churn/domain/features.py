# Признаки клиента на дату среза. Используются только заказы строго ДО даты среза
from __future__ import annotations

import numpy as np
import pandas as pd

# Порядок и состав признаков, которые получает модель
FEATURE_COLUMNS = [
    "n_orders_total",         # всего заказов
    "tenure_days",            # дней с первого заказа
    "days_since_last",        # дней с последнего заказа
    "orders_per_month",       # заказов в месяц за всё время
    "n_orders_recent",        # заказов в недавнем окне (последние 90 дней)
    "n_orders_prev",          # заказов в предыдущем окне (90 дней до этого)
    "orders_change",          # во сколько раз изменилась частота
    "avg_check_recent",       # средний чек в недавнем окне
    "avg_check_prev",         # средний чек в предыдущем окне
    "check_change",           # во сколько раз изменился средний чек
    "total_amount",           # общая сумма покупок
    "mean_gap_days",          # средний интервал между заказами
    "std_gap_days",           # разброс интервалов
    "recency_ratio",          # сколько обычных интервалов уже прошло с последнего заказа
    "share_delivery_recent",  # доля доставки в недавнем окне
    "share_express_recent",   # доля экспресса в недавнем окне
    "share_return_recent",    # доля заказов с возвратом товара в недавнем окне
    "activity_level",         # уровень активности: 0 низкий, 1 средний, 2 высокий
    "month_sin",              # сезонность: месяц среза
    "month_cos",
    "days_to_holiday",        # дней до ближайшего праздника
]


def _days_to_next_holiday(cutoff: pd.Timestamp, holidays: list) -> int:
    best = 366
    for h in holidays:
        month, day = map(int, h.split("-"))
        for year in (cutoff.year, cutoff.year + 1):
            delta = (pd.Timestamp(year=year, month=month, day=day) - cutoff).days
            if delta >= 0:
                best = min(best, delta)
    return best


# Одна строка на клиента (индекс client_id), колонки FEATURE_COLUMNS
#
# «Недавнее окно» = active_window_days до cutoff, «предыдущее» = такое же окно перед ним.
# only_active: оставить клиентов, у которых был хотя бы один заказ в недавнем окне
def build_features(orders: pd.DataFrame, cutoff, cfg: dict, only_active: bool = True) -> pd.DataFrame:
    w = cfg["active_window_days"]
    cutoff = pd.Timestamp(cutoff)

    # Берём только состоявшиеся заказы и только ДО даты среза
    ok = orders[orders["status"].isin(cfg["ok_statuses"]) & (orders["order_dt"] < cutoff)].copy()
    if ok.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS, index=pd.Index([], name="client_id"))

    ok["days_ago"] = (cutoff - ok["order_dt"]).dt.total_seconds() / 86400
    recent = ok["days_ago"] <= w
    prev = (ok["days_ago"] > w) & (ok["days_ago"] <= 2 * w)
    deliv = ok["channel"] == cfg["delivery_value"]

    ok["recent"] = recent.astype(int)
    ok["prev"] = prev.astype(int)
    ok["amt_recent"] = ok["amount"].where(recent, 0.0)
    ok["amt_prev"] = ok["amount"].where(prev, 0.0)
    ok["deliv_recent"] = (deliv & recent).astype(int)
    ok["refund_recent"] = (ok["has_refund"] if "has_refund" in ok.columns else 0) * recent.astype(int)
    ok["express_recent"] = ((ok["is_express"] == 1) & recent).astype(int)

    g = ok.groupby("client_id")
    f = pd.DataFrame(
        {
            "n_orders_total": g.size(),
            "tenure_days": g["days_ago"].max(),
            "days_since_last": g["days_ago"].min(),
            "total_amount": g["amount"].sum(),
            "n_orders_recent": g["recent"].sum(),
            "n_orders_prev": g["prev"].sum(),
            "sum_recent": g["amt_recent"].sum(),
            "sum_prev": g["amt_prev"].sum(),
            "deliv_recent": g["deliv_recent"].sum(),
            "express_recent": g["express_recent"].sum(),
            "refund_recent": g["refund_recent"].sum(),
        }
    )

    # Интервалы между заказами одного клиента
    ok = ok.sort_values(["client_id", "order_dt"])
    gaps = ok.groupby("client_id")["order_dt"].diff().dt.total_seconds() / 86400
    gg = gaps.groupby(ok["client_id"])
    f["mean_gap_days"] = gg.mean()
    f["std_gap_days"] = gg.std()

    n_rec = f["n_orders_recent"].replace(0, np.nan)
    n_prv = f["n_orders_prev"].replace(0, np.nan)
    f["avg_check_recent"] = (f["sum_recent"] / n_rec).fillna(0.0)
    f["avg_check_prev"] = (f["sum_prev"] / n_prv).fillna(0.0)
    both = (f["avg_check_recent"] > 0) & (f["avg_check_prev"] > 0)
    f["check_change"] = np.where(both, f["avg_check_recent"] / f["avg_check_prev"].where(both, 1.0), 1.0)
    f["orders_change"] = (f["n_orders_recent"] + 1) / (f["n_orders_prev"] + 1)
    f["orders_per_month"] = f["n_orders_total"] / f["tenure_days"].clip(lower=30) * 30
    f["mean_gap_days"] = f["mean_gap_days"].fillna(0.0)
    f["std_gap_days"] = f["std_gap_days"].fillna(0.0)
    f["recency_ratio"] = f["days_since_last"] / f["mean_gap_days"].clip(lower=1.0)
    f["share_delivery_recent"] = (f["deliv_recent"] / n_rec).fillna(0.0)
    f["share_express_recent"] = (f["express_recent"] / n_rec).fillna(0.0)
    f["share_return_recent"] = (f["refund_recent"] / n_rec).fillna(0.0)

    # Уровень активности по числу заказов в недавнем окне (пороги в config/default.yaml)
    lv = cfg["activity_levels"]
    f["activity_level"] = np.select(
        [f["n_orders_recent"] <= lv["low_max"], f["n_orders_recent"] <= lv["medium_max"]], [0, 1], default=2
    )

    # Сезонность: одинакова для всех клиентов на одну дату среза, различается между датами
    f["month_sin"] = np.sin(2 * np.pi * cutoff.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * cutoff.month / 12)
    f["days_to_holiday"] = _days_to_next_holiday(cutoff, cfg["holidays"])

    if only_active:
        f = f[f["n_orders_recent"] >= 1]
    return f[FEATURE_COLUMNS].astype(float)