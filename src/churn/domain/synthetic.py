# Генератор синтетических заказов той же схемы, что и выгрузка ВкусВилл.
# Нужен, чтобы разрабатывать и проверять систему без реальных данных.
# К реальным клиентам эти данные отношения не имеют
from __future__ import annotations

import math

import numpy as np
import pandas as pd


# Округа Москвы: доля клиентов и во сколько раз округ меняет склонность к оттоку
DISTRICTS = {
    "ЦАО": (0.10, 0.70), "САО": (0.09, 0.95), "СВАО": (0.10, 1.00), "ВАО": (0.09, 1.20),
    "ЮВАО": (0.10, 1.30), "ЮАО": (0.11, 1.10), "ЮЗАО": (0.09, 0.75), "ЗАО": (0.08, 0.70),
    "СЗАО": (0.08, 0.90), "Зеленоград": (0.03, 1.25), "Новая Москва": (0.13, 1.40),
}


# Насколько регулярно клиент заказывает: 1 это случайные заказы, чем больше, тем ровнее интервалы
SHAPE = 1.4

# Типы ухода и их доли среди уходящих клиентов. У каждого типа свой предупреждающий признак:
# fade: заказы редеют, check: корзина худеет, sudden: уходит без предупреждения,
# newbie: купил один-два раза и не вернулся
CHURN_TYPES = {"fade": 0.46, "check": 0.28, "sudden": 0.10, "newbie": 0.16}


def generate_orders(
    n_clients: int = 4000,
    churn_share: float = 0.45,
    seed: int = 42,
    synth: dict | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Период берём из настроек
    start = pd.Timestamp(synth["start"])
    days = (pd.Timestamp(synth["end"]) - start).days + 1

    # У каждого клиента своя частота заказов (в месяц) и день первого заказа
    base = np.clip(rng.lognormal(np.log(2.8), 0.40, n_clients), 0.3, 15)
    first_day = rng.integers(0, int(days * synth["new_clients_until"]), n_clients)
    # Округ Москвы, из которого заказывает клиент: влияет на вероятность ухода
    names = list(DISTRICTS)
    weights = np.array([DISTRICTS[d][0] for d in names])
    district = rng.choice(names, size=n_clients, p=weights / weights.sum())
    factor = np.array([DISTRICTS[d][1] for d in district])
    will_churn = rng.random(n_clients) < np.clip(churn_share * factor, 0, 0.95)

    # Тип ухода и день ухода. Все уходящие уходят внутри периода, чтобы уход был виден в данных
    kinds = np.array(list(CHURN_TYPES))
    kind = np.where(will_churn, rng.choice(kinds, size=n_clients, p=list(CHURN_TYPES.values())), "stay")
    room = np.maximum(days - first_day - 90, 1)
    churn_day = first_day + 60 + (rng.random(n_clients) * room).astype(int)
    newbie = kind == "newbie"
    churn_day = np.where(newbie, first_day + rng.integers(3, 35, n_clients), churn_day)
    churn_day = np.where(will_churn, churn_day, 10**6)
    # Часть оставшихся клиентов покупает редко, раз в месяц-два: это не отток, но выглядит похоже
    rare = (kind == "stay") & (rng.random(n_clients) < 0.06)
    base = np.where(rare, rng.uniform(0.45, 1.0, n_clients), base)

    # Сезонность: зимой заказов больше, летом меньше
    d = np.arange(days)
    dates = start + pd.to_timedelta(d, unit="D")
    doy = dates.dayofyear.to_numpy()
    season = 1 + synth["winter_amp"] * np.cos(2 * np.pi * (doy - 355) / 365)
    season = season - synth["summer_dip"] * np.exp(-((doy - 200) ** 2) / (2 * 25**2))

    # Праздники: в окне перед датой и в сам день заказов больше или меньше
    month_day = dates.strftime("%m-%d").to_numpy()
    for ef in synth["holiday_effects"]:
        holiday = pd.Timestamp(f"2000-{ef['date']}")
        window = [(holiday - pd.Timedelta(days=k)).strftime("%m-%d") for k in range(ef["before"] + 1)]
        season = np.where(np.isin(month_day, window), season * ef["factor"], season)

    # Ожидаемое число заказов клиента в каждый день. До ухода частота меняется по-разному для разных типов
    rate = base[:, None] / 30 * season[None, :]
    alive = d[None, :] >= first_day[:, None]
    left = churn_day[:, None] - d[None, :]               # сколько дней осталось до ухода
    freq = np.ones_like(rate)
    freq = np.where((kind == "fade")[:, None], np.clip(left / 120, 0.10, 1.0), freq)
    freq = np.where((kind == "check")[:, None], np.clip(0.75 + 0.25 * left / 60, 0.75, 1.0), freq)
    freq = np.where(left <= 0, 0.0, freq)
    # Заказы идут почти регулярно: чем дольше клиент не заказывал, тем вероятнее заказ сегодня
    # (распределение Вейбулла). Так у привычных клиентов нет длинных случайных пауз, а уход заметен
    rate = rate * alive * freq
    gam = math.gamma(1 + 1 / SHAPE)
    counts = np.zeros((n_clients, days), dtype=np.int8)
    elapsed = rng.uniform(0.5, 1.5, n_clients) / (base / 30)
    for t in range(days):
        hazard = SHAPE * (rate[:, t] * gam) ** SHAPE * np.maximum(elapsed, 1.0) ** (SHAPE - 1)
        order = (rng.random(n_clients) < np.clip(hazard, 0, 1)) & alive[:, t]
        counts[:, t] = order
        elapsed = np.where(order, 0.0, elapsed + 1)

    # Превращаем счётчики в отдельные заказы
    idx_c, idx_d = np.nonzero(counts)
    reps = counts[idx_c, idx_d]
    client = np.repeat(idx_c, reps)
    day = np.repeat(idx_d, reps)
    n = len(client)
    left_o = churn_day[client] - day                      # дней до ухода на уровне заказа
    kind_o = kind[client]

    # Свойства клиента: любовь к доставке и экспрессу, обычный чек
    p_deliv = rng.beta(2, 2, n_clients)
    p_express = rng.beta(1, 3, n_clients)
    avg_check = rng.normal(np.log(900), 0.4, n_clients)

    is_delivery = rng.random(n) < p_deliv[client]
    is_express = (is_delivery & (rng.random(n) < p_express[client])).astype(int)
    # Перед уходом у типа check корзина худеет почти вдвое
    shrink = np.where(kind_o == "check", np.clip(0.5 + 0.5 * left_o / 75, 0.5, 1.0), 1.0)
    amount = np.round(np.exp(avg_check[client] + rng.normal(0, 0.35, n)) * shrink, 2)

    # Статусы: небольшая доля отмен и возвратов у всех клиентов
    p_cancel, p_refund = 0.03, 0.015
    u = rng.random(n)
    status = np.where(u < p_cancel, "cancelled", np.where(u < p_cancel + p_refund, "refunded", "completed"))
    seconds = rng.integers(8 * 3600, 22 * 3600, n)

    df = pd.DataFrame(
        {
            "client_id": pd.Series(client).map(lambda i: f"c{i:06d}"),
            "order_dt": dates[day] + pd.to_timedelta(seconds, unit="s"),
            "amount": amount,
            "channel": np.where(is_delivery, "delivery", "store"),
            "is_express": is_express,
            "status": status,
            "district": np.array(district)[client],
        }
    )
    return df.sort_values("order_dt").reset_index(drop=True)