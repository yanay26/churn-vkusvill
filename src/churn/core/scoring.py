# Скоринг: вероятность оттока, группа риска и основной признак риска для каждого клиента
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn.domain.features import build_features

RISK_ORDER = ["высокий", "средний", "низкий"]
TYPE_ORDER = ["новый", "ценный", "обычный"]

# Колонки признаков, которые нужны для таблицы и для определения причины
SHOW_COLUMNS = [
    "days_since_last", "n_orders_recent", "n_orders_prev", "avg_check_recent",
    "avg_check_prev", "recency_ratio", "orders_change", "check_change", "tenure_days", "mean_gap_days",
]


def load_bundle(path) -> dict:
    # Загружает обученную модель вместе с настройками
    return joblib.load(Path(path))


def default_cutoff(orders: pd.DataFrame) -> pd.Timestamp:
    # Дата среза «сейчас»: день после последнего заказа в файле
    return orders["order_dt"].max().normalize() + pd.Timedelta(days=1)


def assign_risk(proba: pd.Series, cfg: dict) -> pd.Series:
    # Группа по порогам калиброванной вероятности из конфига
    high = cfg["risk"]["high_threshold"]
    medium = cfg["risk"]["medium_threshold"]
    out = np.where(proba >= high, "высокий", np.where(proba >= medium, "средний", "низкий"))
    return pd.Series(out, index=proba.index, name="risk_group")


def assign_reason(df: pd.DataFrame, cfg: dict) -> pd.Series:
    # Основной признак риска: первое подходящее правило по порядку, иначе «другое»
    r = cfg["reasons"]
    reason = pd.Series("другое", index=df.index, name="reason")
    # Правила накладываются с конца к началу, чтобы побеждало первое по порядку
    rules = [
        ("редко покупает", df["mean_gap_days"] >= r["rare_gap_days"]),
        ("снизил сумму", df["n_orders_recent"] * df["avg_check_recent"]
         <= r["sum_drop"] * df["n_orders_prev"] * df["avg_check_prev"]),
        ("снизил средний чек", df["check_change"] <= r["check_drop"]),
        ("снизил частоту", df["orders_change"] <= r["orders_drop"]),
        ("давно не покупал", df["recency_ratio"] >= r["overdue_ratio"]),
    ]
    for name, mask in rules:
        reason[mask] = name
    return reason


def assign_client_type(df: pd.DataFrame, cfg: dict) -> pd.Series:
    # Тип клиента: новый, ценный или обычный (границы в конфиге)
    t = cfg["client_types"]
    total = df["n_orders_recent"] * df["avg_check_recent"]          # сумма покупок за недавнее окно
    border = total.quantile(1 - t["valuable_top_share"])            # с какой суммы клиент считается ценным
    is_new = df["tenure_days"] <= t["new_max_tenure_days"]
    is_valuable = ~is_new & (total >= border)
    out = np.where(is_new, "новый", np.where(is_valuable, "ценный", "обычный"))
    return pd.Series(out, index=df.index, name="client_type")


def score_orders(orders: pd.DataFrame, bundle: dict, cfg: dict, cutoff=None) -> pd.DataFrame:
    # Таблица активных клиентов, сверху самые рискованные
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else default_cutoff(orders)
    feats = build_features(orders, cutoff, cfg)
    columns = ["client_id", "churn_proba", "risk_group", "reason", "client_type", "days_since_last",
               "n_orders_recent", "n_orders_prev", "avg_check_recent", "sum_recent"]
    if feats.empty:
        return pd.DataFrame(columns=columns)

    proba = pd.Series(bundle["model"].predict_proba(feats[bundle["features"]])[:, 1], index=feats.index)
    res = feats[SHOW_COLUMNS].copy()
    res.insert(0, "churn_proba", proba.round(4))
    res.insert(1, "risk_group", assign_risk(proba, cfg))
    res.insert(2, "reason", assign_reason(feats, cfg))
    res.insert(3, "client_type", assign_client_type(feats, cfg))
    res["days_since_last"] = res["days_since_last"].round().astype(int)
    res["avg_check_recent"] = res["avg_check_recent"].round(0)
    res["sum_recent"] = (feats["n_orders_recent"] * feats["avg_check_recent"]).round(0)
    res = res.sort_values("churn_proba", ascending=False).reset_index()
    return res[columns]