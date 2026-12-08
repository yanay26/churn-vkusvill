# Определение оттока: целевая переменная на дату среза
from __future__ import annotations

import numpy as np
import pandas as pd


# Личный срок клиента в днях: 3 обычных интервала между его заказами (число из конфига).
# Не меньше horizon_days (у клиента с одним заказом интервала нет, он получает минимум) и не больше horizon_max_days
def client_horizon(mean_gap, cfg: dict) -> np.ndarray:
    days = np.ceil(cfg["horizon_gap_factor"] * np.asarray(mean_gap, dtype=float))
    return np.clip(days, cfg["horizon_days"], cfg["horizon_max_days"])


# 1 = отток: у клиента нет состоявшихся заказов в течение его личного срока после cutoff
#
# mean_gap: обычный интервал между заказами клиента (признак mean_gap_days, по порядку client_ids).
# Метка смотрит ТОЛЬКО в будущее от cutoff, а срок считается по прошлому (признаки смотрят только до cutoff)
def make_labels(orders: pd.DataFrame, cutoff, cfg: dict, client_ids, mean_gap) -> pd.Series:
    cutoff = pd.Timestamp(cutoff)
    ids = pd.Index(client_ids)
    limit = cutoff + pd.to_timedelta(client_horizon(mean_gap, cfg), unit="D")
    ok = orders[orders["status"].isin(cfg["ok_statuses"]) & (orders["order_dt"] >= cutoff)]
    first_order = ok.groupby("client_id")["order_dt"].min().reindex(ids)
    churn = first_order.isna().to_numpy() | (first_order.to_numpy() >= limit.to_numpy())
    return pd.Series(churn.astype(int), index=ids, name="churn")
