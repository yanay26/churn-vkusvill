"""Генератор синтетических заказов той же схемы, что и выгрузка ВкусВилл.

Нужен, чтобы разрабатывать и проверять систему без реальных данных.
К реальным клиентам эти данные отношения не имеют.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_orders(
    n_clients: int = 4000,
    days: int = 900,
    start: str = "2023-10-01",
    churn_share: float = 0.45,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # у каждого клиента своя частота заказов (в месяц) и день первого заказа
    base = np.clip(rng.lognormal(np.log(2.5), 0.6, n_clients), 0.3, 15)
    first_day = rng.integers(0, days // 2, n_clients)
    will_churn = rng.random(n_clients) < churn_share
    churn_day = np.where(will_churn, first_day + rng.integers(60, days, n_clients), 10**6)

    # сезонность: пик в конце декабря, летний спад, предновогодний всплеск
    d = np.arange(days)
    dates = pd.Timestamp(start) + pd.to_timedelta(d, unit="D")
    doy = dates.dayofyear.to_numpy()
    season = 1 + 0.25 * np.cos(2 * np.pi * (doy - 355) / 365)
    season = season - 0.10 * np.exp(-((doy - 200) ** 2) / (2 * 25**2))
    season = season + 0.30 * np.exp(-((doy - 365) ** 2) / (2 * 4**2))

    # ожидаемое число заказов клиента в каждый день; перед уходом активность затухает
    rate = base[:, None] / 30 * season[None, :]
    alive = d[None, :] >= first_day[:, None]
    to_churn = churn_day[:, None] - d[None, :]
    decay = np.where(to_churn <= 0, 0.0, np.clip(to_churn / 45, 0.25, 1.0))
    counts = rng.poisson(rate * alive * decay)

    # превращаем счётчики в отдельные заказы
    idx_c, idx_d = np.nonzero(counts)
    reps = counts[idx_c, idx_d]
    client = np.repeat(idx_c, reps)
    day = np.repeat(idx_d, reps)
    n = len(client)

    # свойства клиента: любовь к доставке и экспрессу, обычный чек
    p_deliv = rng.beta(2, 2, n_clients)
    p_express = rng.beta(1, 3, n_clients)
    avg_check = rng.normal(np.log(900), 0.4, n_clients)

    is_delivery = rng.random(n) < p_deliv[client]
    is_express = (is_delivery & (rng.random(n) < p_express[client])).astype(int)
    amount = np.round(np.exp(avg_check[client] + rng.normal(0, 0.35, n)), 2)
    status = rng.choice(["completed", "cancelled", "refunded"], size=n, p=[0.94, 0.04, 0.02])
    seconds = rng.integers(8 * 3600, 22 * 3600, n)

    df = pd.DataFrame(
        {
            "client_id": pd.Series(client).map(lambda i: f"c{i:06d}"),
            "order_dt": dates[day] + pd.to_timedelta(seconds, unit="s"),
            "amount": amount,
            "channel": np.where(is_delivery, "delivery", "store"),
            "is_express": is_express,
            "status": status,
        }
    )
    return df.sort_values("order_dt").reset_index(drop=True)