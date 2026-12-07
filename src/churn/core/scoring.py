# Скоринг: вероятность оттока, группа риска и основной признак риска для каждого клиента
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn.domain.features import build_features

RISK_ORDER = ["высокий", "средний", "низкий"]
# Вероятность оттока не бывает ровно 0 или 100%, поэтому показываем её в этих пределах
PROBA_MIN, PROBA_MAX = 0.01, 0.95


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


def signal_masks(df: pd.DataFrame, cfg: dict) -> dict:
    # Сигналы по данным клиента: по ним выбираем основной признак риска и подходящие действия.
    # Пороги берём из раздела reasons конфига
    r = cfg["reasons"]
    # Давность считаем только у клиентов с историей: у кого один заказ, интервала между заказами нет
    has_history = df["mean_gap_days"] > 0
    return {
        # Мало заказов и первый заказ недавно
        "new": (df["tenure_days"] <= cfg["client_types"]["new_max_tenure_days"])
               & (df["n_orders_total"] <= r.get("new_max_orders", 2)),
        # Без заказа дольше своего обычного интервала (due) и заметно дольше (overdue)
        "due": has_history & (df["recency_ratio"] >= r.get("due_ratio", 1.0)),
        "overdue": has_history & (df["recency_ratio"] >= r["overdue_ratio"]),
        "freq": df["orders_change"] <= r["orders_drop"],
        "check": df["check_change"] <= r["check_drop"],
        "sum": df["n_orders_recent"] * df["avg_check_recent"] <= r["sum_drop"] * df["n_orders_prev"] * df["avg_check_prev"],
        "rare": df["mean_gap_days"] >= r["rare_gap_days"],
    }


def assign_reason(df: pd.DataFrame, cfg: dict) -> pd.Series:
    # Основной признак риска: первое подходящее правило по порядку, иначе «другое»
    m = signal_masks(df, cfg)
    reason = pd.Series("другое", index=df.index, name="reason")
    # Правила накладываются с конца к началу, чтобы побеждало первое по порядку
    rules = [("редко покупает", m["rare"]), ("снизил сумму", m["sum"]), ("снизил средний чек", m["check"]),
             ("снизил частоту", m["freq"]), ("давно не покупал", m["overdue"]), ("новый клиент", m["new"])]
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


def client_segments(orders: pd.DataFrame, cutoff, cfg: dict) -> pd.DataFrame:
    # Разрезы для анализа: округ Москвы (по последнему заказу) и основной канал заказов клиента
    ok = orders[orders["status"].isin(cfg["ok_statuses"]) & (orders["order_dt"] < cutoff)].sort_values("order_dt")
    deliv = (ok["channel"] == cfg["delivery_value"]).groupby(ok["client_id"]).mean()
    kind = pd.Series(np.where(deliv >= 0.7, "доставка", np.where(deliv <= 0.3, "магазин", "смешанный")), index=deliv.index)
    out = pd.DataFrame({"channel_kind": kind})
    if "district" in ok.columns:
        out["district"] = ok.groupby("client_id")["district"].last()
    else:
        out["district"] = "Не определён"
    return out


def score_orders(orders: pd.DataFrame, bundle: dict, cfg: dict, cutoff=None) -> pd.DataFrame:
    # Таблица активных клиентов, сверху самые рискованные.
    # Признаки модели сохраняем в таблице: по ним потом объясняем риск каждого клиента
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else default_cutoff(orders)
    feats = build_features(orders, cutoff, cfg)
    columns = ["client_id", "churn_proba", "risk_group", "reason", "client_type", "sum_recent",
               "channel_kind", "district"] + list(bundle["features"])
    if feats.empty:
        return pd.DataFrame(columns=columns)

    proba = pd.Series(bundle["model"].predict_proba(feats[bundle["features"]])[:, 1], index=feats.index)
    proba = proba.clip(PROBA_MIN, PROBA_MAX)
    res = feats[bundle["features"]].copy()
    res.insert(0, "churn_proba", proba.round(4))
    res.insert(1, "risk_group", assign_risk(proba, cfg))
    res.insert(2, "reason", assign_reason(feats, cfg))
    res.insert(3, "client_type", assign_client_type(feats, cfg))
    res["sum_recent"] = (feats["n_orders_recent"] * feats["avg_check_recent"]).round(0)
    seg = client_segments(orders, cutoff, cfg).reindex(feats.index)
    res["channel_kind"] = seg["channel_kind"].fillna("смешанный")
    res["district"] = seg["district"].fillna("Не определён")
    res = res.sort_values("churn_proba", ascending=False).reset_index()
    return res[columns]