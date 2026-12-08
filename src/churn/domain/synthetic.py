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


# Насколько регулярно клиент заказывает: 1 это случайные заказы, чем больше, тем ровнее интервалы (у продуктовых клиентов привычный ритм)
SHAPE = 3.0

# Во сколько часов делают заказы (с 8 до 21). Будни: утро и вечер; суббота: много утром, вечером меньше всего;
# воскресенье: наоборот, больше вечером
HOUR_WEIGHTS = {
    "weekday": [4, 5, 4, 3, 3, 3, 3, 3, 4, 6, 8, 9, 8, 5],
    "sat": [8, 10, 11, 10, 8, 6, 4, 3, 2, 2, 2, 2, 1.5, 1],
    "sun": [2, 3, 4, 4, 4, 4, 5, 6, 8, 10, 11, 11, 9, 6],
}

# Типы ухода и их доли среди уходящих клиентов. У каждого типа свой предупреждающий признак:
# fade: заказы редеют, check: корзина худеет, sudden: уходит без предупреждения,
# newbie: купил один-два раза и не вернулся
CHURN_TYPES = {"fade": 0.52, "check": 0.30, "sudden": 0.04, "newbie": 0.14}


def generate_orders(
    n_clients: int = 4000,
    churn_share: float | None = None,
    seed: int = 42,
    synth: dict | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    churn_share = synth["churn_share"] if churn_share is None else churn_share

    # Период берём из настроек
    start = pd.Timestamp(synth["start"])
    days = (pd.Timestamp(synth["end"]) - start).days + 1

    # У каждого клиента свой обычный чек и своя частота заказов (в месяц). Одно от другого не зависит:
    # заказы на 8 000 рублей бывают и раз в месяц, и каждую неделю
    tiers = synth["tiers"]
    tier = rng.choice(len(tiers), size=n_clients, p=[t["share"] for t in tiers])
    avg_check = np.log([t["check"] for t in tiers])[tier] + rng.normal(0, 0.30, n_clients)
    base = np.clip(rng.lognormal(np.log(synth["orders_per_month"]), synth["orders_sigma"], n_clients), 0.3, 15)
    # День первого заказа
    # Сервис растёт: новые клиенты приходят всё активнее, поэтому к концу периода большинство клиентов недавние
    first_day = (int(days * synth["new_clients_until"]) * rng.random(n_clients) ** synth["growth_power"]).astype(int)
    # Округ Москвы, из которого заказывает клиент: влияет на вероятность ухода
    names = list(DISTRICTS)
    weights = np.array([DISTRICTS[d][0] for d in names])
    district = rng.choice(names, size=n_clients, p=weights / weights.sum())
    factor = np.array([DISTRICTS[d][1] for d in district])
    will_churn = rng.random(n_clients) < np.clip(churn_share * factor, 0, 0.95)

    # Тип ухода и день ухода. Все уходящие уходят внутри периода, чтобы уход был виден в данных
    kinds = np.array(list(CHURN_TYPES))
    kind = np.where(will_churn, rng.choice(kinds, size=n_clients, p=list(CHURN_TYPES.values())), "stay")
    # Уход может случиться в любой момент после первых недель: у каждого уходящего он наступает через случайное время,
    # поэтому доля уходящих среди активных клиентов не растёт к концу периода. Часть уходов приходится на время после конца файла
    # Уходят неравномерно по месяцам: летом (июль, август) и в январе чаще, в ноябре и декабре реже.
    # Для этого день ухода берём случайно и оставляем с вероятностью, пропорциональной коэффициенту месяца
    mf = np.array(synth["churn_month_factors"], dtype=float)
    churn_day = np.zeros(n_clients, dtype=int)
    todo = np.ones(n_clients, dtype=bool)
    for _ in range(30):
        cand = first_day + 45 + rng.exponential(synth["churn_scale_days"], n_clients).astype(int)
        month = (start + pd.to_timedelta(np.minimum(cand, 10**5), unit="D")).month.to_numpy()
        keep = todo & (rng.random(n_clients) < mf[month - 1] / mf.max())
        churn_day = np.where(keep, cand, churn_day)
        todo = todo & ~keep
        if not todo.any():
            break
    churn_day = np.where(todo, cand, churn_day)
    newbie = kind == "newbie"
    churn_day = np.where(newbie, first_day + rng.integers(3, 35, n_clients), churn_day)
    churn_day = np.where(will_churn, churn_day, 10**6)
    # Часть оставшихся клиентов покупает редко, раз в месяц-два: это не отток, но выглядит похоже
    rare = (kind == "stay") & (rng.random(n_clients) < 0.03)
    base = np.where(rare, rng.uniform(0.45, 1.0, n_clients), base)
    # Ещё два вида поведения у тех, кто не уходит. Пауза: клиент на 25-70 дней пропадает (отпуск, поездка) и возвращается.
    # Рост: клиент со временем заказывает чаще
    stay = kind == "stay"
    pause = stay & (rng.random(n_clients) < synth["pause_share"])
    pause_start = first_day + 90 + (rng.random(n_clients) * np.maximum(days - first_day - 200, 1)).astype(int)
    pause_end = pause_start + rng.integers(25, 71, n_clients)
    grow = stay & ~pause & (rng.random(n_clients) < synth["growth_share"])

    # Сезонность: зимой заказов больше, летом меньше
    d = np.arange(days)
    dates = start + pd.to_timedelta(d, unit="D")
    doy = dates.dayofyear.to_numpy()
    season = 1 + synth["winter_amp"] * np.cos(2 * np.pi * (doy - 355) / 365)
    season = season - synth["summer_dip"] * np.exp(-((doy - 200) ** 2) / (2 * 25**2))

    # Дни недели и дни зарплаты (10 и 25 числа, плюс предыдущий день): в эти дни заказов больше
    season = season * np.array(synth["weekday_factors"])[dates.dayofweek.to_numpy()]
    payday = np.isin(dates.day.to_numpy(), [d for p in synth["payday_days"] for d in (p - 1, p)])
    season = np.where(payday, season * synth["payday_factor"], season)

    # Праздники: в окне перед датой и в сам день заказов больше или меньше
    month_day = dates.strftime("%m-%d").to_numpy()
    for ef in synth["holiday_effects"]:
        holiday = pd.Timestamp(f"2000-{ef['date']}")
        window = [(holiday - pd.Timedelta(days=k)).strftime("%m-%d") for k in range(ef["before"] + 1)]
        season = np.where(np.isin(month_day, window), season * ef["factor"], season)

    # Ожидаемое число заказов клиента в каждый день. До ухода частота меняется по-разному для разных типов
    # Сезон входит в корень степени формы: в распределении Вейбулла частота действует в степени SHAPE, и так день с коэффициентом 1,4 даёт на 40% больше заказов, а не в 2,7 раза
    rate = base[:, None] / 30 * (season ** (1 / SHAPE))[None, :]
    alive = d[None, :] >= first_day[:, None]
    left = churn_day[:, None] - d[None, :]               # сколько дней осталось до ухода
    freq = np.ones_like(rate)
    freq = np.where((kind == "fade")[:, None], np.clip(left / 120, 0.10, 1.0), freq)
    freq = np.where((kind == "check")[:, None], np.clip(0.75 + 0.25 * left / 60, 0.75, 1.0), freq)
    freq = np.where(left <= 0, 0.0, freq)
    freq = np.where(grow[:, None], np.clip(0.6 + 0.7 * (d[None, :] - first_day[:, None]) / 365, 0.6, 1.3), freq)
    in_pause = pause[:, None] & (d[None, :] >= pause_start[:, None]) & (d[None, :] < pause_end[:, None])
    freq = np.where(in_pause, 0.0, freq)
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

    # Свойства клиента: любовь к доставке и экспрессу
    p_deliv = rng.beta(2, 2, n_clients)
    p_express = rng.beta(1, 3, n_clients)

    is_delivery = rng.random(n) < p_deliv[client]
    is_express = (is_delivery & (rng.random(n) < p_express[client])).astype(int)
    # Перед уходом у типа check корзина худеет почти вдвое
    shrink = np.where(kind_o == "check", np.clip(0.5 + 0.5 * left_o / 75, 0.5, 1.0), 1.0)
    # Изредка клиент делает большую закупку: в 2-3 раза крупнее обычного заказа
    big = np.where(rng.random(n) < synth["big_order_share"], rng.uniform(2.0, 3.0, n), 1.0)
    amount = np.exp(avg_check[client] + rng.normal(0, 0.35, n)) * shrink * big
    amount = np.where(amount > 12000, rng.uniform(9000, 12000, n), amount)   # потолок около 12 000, без «стенки» на одной сумме
    amount = np.round(np.maximum(amount, 150), 2)

    # Статусы: отмены (3%) и редкие полные возвраты заказа (0,2%: например, курьер не довёз).
    # Чаще бывает возврат отдельного товара (разбитая банка, повреждённая упаковка): заказ остаётся completed,
    # но в нём отмечен has_refund. Это бывает не у всех: склонны к нему около четверти клиентов, и то в ~3% своих заказов.
    # Перед уходом недовольные клиенты (fade, check) жалуются вдвое чаще
    p_cancel, p_full = 0.03, 0.002
    prone = rng.random(n_clients) < 0.25
    p_item = np.where(prone, 0.03, 0.002)[client]
    upset = np.isin(kind_o, ["fade", "check"]) & (left_o <= 60)
    p_item = np.where(upset, p_item * 2.0, p_item)
    u = rng.random(n)
    status = np.where(u < p_cancel, "cancelled", np.where(u < p_cancel + p_full, "refunded", "completed"))
    has_refund = ((rng.random(n) < p_item) & (status == "completed")).astype(int)
    # Время заказа зависит от дня недели
    dow = dates.dayofweek.to_numpy()[day]
    hour = np.empty(n, dtype=int)
    for key, mask in (("weekday", dow < 5), ("sat", dow == 5), ("sun", dow == 6)):
        w = np.array(HOUR_WEIGHTS[key], dtype=float)
        hour[mask] = 8 + rng.choice(len(w), size=int(mask.sum()), p=w / w.sum())
    seconds = hour * 3600 + rng.integers(0, 3600, n)

    df = pd.DataFrame(
        {
            "client_id": pd.Series(client).map(lambda i: f"c{i:06d}"),
            "order_dt": dates[day] + pd.to_timedelta(seconds, unit="s"),
            "amount": amount,
            "channel": np.where(is_delivery, "delivery", "store"),
            "is_express": is_express,
            "status": status,
            "has_refund": has_refund,
            "district": np.array(district)[client],
        }
    )
    return df.sort_values("order_dt").reset_index(drop=True)