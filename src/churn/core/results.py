# Сводка и выгрузка результатов скоринга
from __future__ import annotations

import io

import pandas as pd

from churn.core.scoring import RISK_ORDER
from churn.core.train import evaluate

# Порядок причин риска на графике, «другое» всегда последняя
REASON_ORDER = ["давно не покупал", "снизил частоту", "снизил средний чек", "снизил сумму", "другое"]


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


def top_n(scored: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    # Первые n клиентов с самой высокой вероятностью оттока (таблица уже отсортирована)
    return scored.head(n)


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


def reason_counts_high(scored: pd.DataFrame) -> pd.DataFrame:
    # Данные для графика: сколько клиентов высокого риска в каждой причине (все пять, даже нулевые)
    high = scored[scored["risk_group"] == "высокий"]
    counts = high["reason"].value_counts().reindex(REASON_ORDER).fillna(0).astype(int)
    return pd.DataFrame({"reason": REASON_ORDER, "clients": counts.to_numpy()})


def display_table(scored: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    # Таблица в том виде, как её видит аналитик: русские названия, проценты, целые числа
    w = cfg["active_window_days"]
    out = pd.DataFrame({
        "ID клиента": scored["client_id"],
        "Вероятность оттока, %": (scored["churn_proba"] * 100).round(1),
        "Группа риска": scored["risk_group"].str.capitalize(),
        "Дней с последней покупки": scored["days_since_last"].astype(int),
        f"Покупок за {w} дней": scored["n_orders_recent"].astype(int),
        f"Покупок за предыдущие {w} дней": scored["n_orders_prev"].astype(int),
        "Средний чек": scored["avg_check_recent"].round(0).astype(int),
        f"Сумма за {w} дней": scored["sum_recent"].round(0).astype(int),
        "Основной признак риска": scored["reason"].str.capitalize(),
    })
    return out.reset_index(drop=True)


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