# Проверка рекомендаций без интернета: вместо GigaChat подставляем заглушку

import pandas as pd

from churn.config import load_config
from churn.core.recommend import CATALOG, RecommendError, build_messages, candidates, choose_actions, explain_text, facts_from_row, recommend, rule_action, signals

cfg = load_config()
cfg["recommendations"]["max_actions"] = 3


def make_row(**kw):
    base = {"client_type": "обычный", "days_since_last": 20.0, "mean_gap_days": 10.0, "recency_ratio": 2.0,
            "orders_change": 1.0, "check_change": 1.0, "n_orders_recent": 4, "n_orders_prev": 4,
            "avg_check_recent": 900.0, "avg_check_prev": 900.0, "sum_recent": 3600.0, "tenure_days": 400,
            "n_orders_total": 30,
            "share_delivery_recent": 0.75, "share_express_recent": 0.2}
    base.update(kw)
    return pd.Series(base)


def data_for(reason, group="высокий"):
    return {"risk_group": group, "reason": reason, "total": 0.66, "base": 0.15, "other": 0.0,
            "items": [{"name": "Сезонность (месяц): -0,50", "delta": 0.5}, {"name": "Дней с последнего заказа: 69,23", "delta": 0.3954},
                      {"name": "Заказов в месяц за всё время: 5,52", "delta": -0.0385}]}


class Fake:
    def __init__(self, answer): self.answer = answer
    def complete(self, messages):
        if isinstance(self.answer, Exception): raise self.answer
        return self.answer


# Сигналы и подходящие действия
overdue = make_row()                                                  # без заказа 2 интервала
assert candidates(signals(overdue, cfg)) == [3, 7, 1]
assert candidates(signals(make_row(recency_ratio=0.4, days_since_last=4), cfg)) == []           # ничего не ухудшилось
assert candidates(signals(make_row(recency_ratio=0.4, orders_change=0.3, n_orders_recent=1, n_orders_prev=4), cfg)) == [1, 3, 2]
assert candidates(signals(make_row(recency_ratio=0.4, check_change=0.5, avg_check_recent=450.0), cfg)) == [4, 5]
new = make_row(recency_ratio=0.0, mean_gap_days=0.0, tenure_days=20, n_orders_total=1, n_orders_recent=1, n_orders_prev=0)
assert candidates(signals(new, cfg)) == [6]
short = make_row(recency_ratio=0.4, orders_change=0.3, n_orders_total=3)
assert candidates(signals(short, cfg)) == [1, 3] and signals(short, cfg)["short_history"]    # без «Любимого продукта»

# Выбор действий: первое по основной причине, остальные из разных групп
assert choose_actions([3, 7, 1], "давно не покупал", 3) == [3, 7]              # 1 и 3 из одной группы
assert choose_actions([1, 3, 2], "снизил частоту", 3) == [1]
assert choose_actions([4, 5], "снизил средний чек", 3) == [4]
assert choose_actions([3, 7, 1], "давно не покупал", 1) == [3]
assert choose_actions([6], "новый клиент", 3) == [6]
assert choose_actions([3, 7, 1], "другое", 3) == [3, 7]

# Пояснение собирает система из цифр
ex = explain_text(signals(overdue, cfg), overdue, cfg)
assert "20 дн." in ex and "10 дн." in ex and "потерял" not in ex
assert "Заказ всего один" in explain_text(signals(new, cfg), new, cfg)

# Что уходит модели
row = overdue
sig = signals(row, cfg)
chosen = choose_actions(candidates(sig), "давно не покупал", 3)
text = "\n".join(m["content"] for m in build_messages(data_for("давно не покупал"), cfg, facts_from_row(row, cfg), chosen, ex))
assert "c000650" not in text and "69,23" in text and "Что видно по данным" in text
assert "Сезонность" not in text.split("Что сильнее всего")[1].split("Выбранные")[0]      # календарные признаки не передаём
assert "1. Напомнить о привычных товарах" in text and "2. Отправить короткий опрос" in text
assert "тематическую подборку" not in text.split("Выбранные действия")[1]
assert "личного контакта" in text and "Пример формата" in text and "Канал за последние 90 дней: доставка 75%" in text
assert "не пиши, через сколько дней" in text and "не придумывай причины" in text.lower()

# Клиент с одним заказом: признаки про интервал не уходят модели
data_one = {**data_for("новый клиент"), "items": [{"name": "Сколько обычных интервалов прошло без заказа: 83,24", "delta": 0.19},
                                                   {"name": "Дней с последнего заказа: 83,24", "delta": 0.39}]}
text1 = "\n".join(m["content"] for m in build_messages(data_one, cfg, facts_from_row(new, cfg), [6], "x", has_interval=False))
assert "обычных интервалов прошло" not in text1 and "Дней с последнего заказа: значение 83,24" in text1 and "обычного интервала между заказами нет" in text1

# Ответ модели
ok = recommend(data_for("давно не покупал"), cfg, row=row, provider=Fake('```json\n{"how": ["Отправить уведомление", "Короткий опрос"]}\n```'))
assert ok["source"] == "llm" and ok["actions"] == [CATALOG[3][0], CATALOG[7][0]] and ok["details"] == ["Отправить уведомление", "Короткий опрос"] and ok["comment"] == ex, ok
for bad in ["просто текст", '{"how": []}', '{"how": "1"}', "{плохой json}"]:
    r = recommend(data_for("давно не покупал"), cfg, row=row, provider=Fake(bad))
    assert r["source"] == "rules" and r["actions"] == [CATALOG[3][0], CATALOG[7][0]] and r["notice"] and r["comment"], (bad, r)
r = recommend(data_for("давно не покупал"), cfg, row=row, provider=Fake(RecommendError("Не удалось связаться с GigaChat")))
assert r["source"] == "rules" and "GigaChat" in r["notice"]

# Наблюдение: модель не вызывается
calm = make_row(recency_ratio=0.4, days_since_last=4)
r = recommend(data_for("другое"), cfg, row=calm, provider=Fake(RecommendError("не должно вызываться")))
assert r["observe"] and r["actions"] == [CATALOG[8][0]] and "не ухудшилось" in r["comment"] and not r["notice"], r
assert recommend(data_for("давно не покупал", "низкий"), cfg, row=row)["actions"] == []
assert rule_action("давно не покупал") == CATALOG[3][0] and rule_action("другое") == CATALOG[8][0]
print("recommend ok")