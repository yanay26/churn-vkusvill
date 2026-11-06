"""Определение оттока: целевая переменная на дату среза."""
from __future__ import annotations

import pandas as pd


def make_labels(orders: pd.DataFrame, cutoff, cfg: dict, client_ids) -> pd.Series:
    """1 = отток: у клиента нет состоявшихся заказов в [cutoff, cutoff + horizon_days).

    Смотрит ТОЛЬКО в будущее от cutoff. Признаки (features.py) смотрят только в прошлое.
    """
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=cfg["horizon_days"])
    ok = orders["status"].isin(cfg["ok_statuses"])
    in_horizon = (orders["order_dt"] >= cutoff) & (orders["order_dt"] < end)
    returned = set(orders.loc[ok & in_horizon, "client_id"])
    churn = ~pd.Index(client_ids).isin(returned)
    return pd.Series(churn.astype(int), index=client_ids, name="churn")