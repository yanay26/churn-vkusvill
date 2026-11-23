# Сводка и выгрузка результатов скоринга
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from churn.core.scoring import RISK_ORDER
from churn.core.train import evaluate, shap_explainer, shap_values

# Порядок причин риска на графике, «другое» всегда последняя
REASON_ORDER = ["давно не покупал", "снизил частоту", "снизил средний чек", "снизил сумму",
                "редко покупает", "другое"]

# Понятные названия признаков модели для вкладки «О модели»
FEATURE_LABELS = {
    "n_orders_total": "Всего заказов",
    "tenure_days": "Дней с первого заказа",
    "days_since_last": "Дней с последнего заказа",
    "orders_per_month": "Заказов в месяц за всё время",
    "n_orders_recent": "Заказов за последние 90 дней",
    "n_orders_prev": "Заказов за предыдущие 90 дней",
    "orders_change": "Изменение частоты заказов",
    "avg_check_recent": "Средний чек за 90 дней",
    "avg_check_prev": "Средний чек за предыдущие 90 дней",
    "check_change": "Изменение среднего чека",
    "total_amount": "Общая сумма покупок",
    "mean_gap_days": "Средний интервал между заказами",
    "std_gap_days": "Разброс интервалов между заказами",
    "recency_ratio": "Сколько обычных интервалов прошло без заказа",
    "share_delivery_recent": "Доля доставки в заказах",
    "share_express_recent": "Доля экспресса в заказах",
    "activity_level": "Уровень активности",
    "month_sin": "Сезонность (месяц)",
    "month_cos": "Сезонность (месяц), вторая часть",
    "days_to_holiday": "Дней до ближайшего праздника",
}

MONTHS_SHORT = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]
MONTHS_FULL = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
               "сентябрь", "октябрь", "ноябрь", "декабрь"]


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


def to_csv_bytes(scored: pd.DataFrame) -> bytes:
    # CSV, который Excel открывает без проблем: разделитель «;», запятая в дробных числах,
    # кодировка UTF-8 с BOM (иначе русский текст может превратиться в кракозябры)
    buf = io.StringIO()
    scored.to_csv(buf, index=False, sep=";", decimal=",")
    return buf.getvalue().encode("utf-8-sig")


def to_records(df: pd.DataFrame) -> list:
    # Таблица в список словарей, чтобы её можно было отдать как JSON
    return json.loads(df.to_json(orient="records", force_ascii=False))


def group_counts(scored: pd.DataFrame) -> dict:
    # Данные для карточек: всего активных клиентов и по каждой группе число и доля
    total = len(scored)
    groups = {}
    for g in RISK_ORDER:
        n = int((scored["risk_group"] == g).sum())
        groups[g] = {"clients": n, "share": n / total if total else 0.0}
    return {"total": total, "groups": groups}


def display_table(scored: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    # Таблица в том виде, как её видит аналитик: русские названия, проценты, целые числа
    w = cfg["active_window_days"]
    # Для низкого риска действие не предлагаем
    action = scored["reason"].map(cfg["actions"]).where(scored["risk_group"] != "низкий", "—").fillna("")
    out = pd.DataFrame({
        "ID клиента": scored["client_id"],
        "Вероятность оттока, %": (scored["churn_proba"] * 100).round(1),
        "Группа риска": scored["risk_group"].str.capitalize(),
        "Тип клиента": scored["client_type"].str.capitalize(),
        "Основной признак риска": scored["reason"].str.capitalize(),
        "Что сделать": action,
        "Дней с последней покупки": scored["days_since_last"].round().astype(int),
        f"Покупок за {w} дней": scored["n_orders_recent"].astype(int),
        f"Покупок за предыдущие {w} дней": scored["n_orders_prev"].astype(int),
        "Средний чек": scored["avg_check_recent"].round(0).astype(int),
        f"Сумма за {w} дней": scored["sum_recent"].round(0).astype(int),
    })
    return out.reset_index(drop=True)


def summary_cube(scored: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    # Сводка для экрана: по каждому сочетанию «тип клиента, группа риска, признак» число клиентов,
    # сумма вероятностей оттока и оценка потерь выручки за месяц (вероятность x траты клиента за месяц).
    # Из неё экран сам считает карточки и прогноз для любого типа клиента, не запрашивая сервер заново
    monthly = scored["sum_recent"] * 30 / cfg["active_window_days"]
    cube = (scored.assign(loss=scored["churn_proba"] * monthly)
            .groupby(["client_type", "risk_group", "reason"])
            .agg(clients=("churn_proba", "size"), proba_sum=("churn_proba", "sum"), loss=("loss", "sum"))
            .reset_index())
    cube["proba_sum"] = cube["proba_sum"].round(3)
    cube["loss"] = cube["loss"].round(0)
    return cube


def filter_scored(scored: pd.DataFrame, client_type=None, risk_group=None, reason=None, q=None) -> pd.DataFrame:
    # Отбор клиентов для таблицы и скачивания. Пустое условие означает «все»
    mask = pd.Series(True, index=scored.index)
    if client_type:
        mask &= scored["client_type"] == client_type
    if risk_group:
        mask &= scored["risk_group"] == risk_group
    if reason:
        mask &= scored["reason"] == reason
    if q:
        mask &= scored["client_id"].astype(str).str.contains(q.strip(), case=False, regex=False)
    return scored[mask]


def forecast_next_period(scored: pd.DataFrame, cfg: dict, cutoff) -> dict:
    # Прогноз на ближайший период длиной horizon_days: ожидаемый отток = сумма вероятностей всех клиентов
    h = cfg["horizon_days"]
    start = pd.Timestamp(cutoff)
    end = start + pd.Timedelta(days=h - 1)
    # Если период начинается с 1-го числа, называем его месяцем, иначе просто «30 дней с даты»
    label = f"{MONTHS_FULL[start.month - 1]} {start.year}" if start.day == 1 else f"{h} дней с {start:%d.%m.%Y}"
    total = len(scored)
    expected = float(scored["churn_proba"].sum())
    return {
        "label": label,
        "start": start.strftime("%d.%m.%Y"),
        "end": end.strftime("%d.%m.%Y"),
        "expected": expected,
        "total": total,
        "share": expected / total if total else 0.0,
    }


def monthly_churn(orders: pd.DataFrame, cfg: dict, cutoff, months: int = 12) -> list:
    # Фактический отток по месяцам. На 1-е число каждого месяца берём активных клиентов
    # (был заказ за последние active_window_days) и смотрим, кто не вернулся за horizon_days.
    # Месяцы, у которых будущее ещё не наступило, не считаем
    w, h = cfg["active_window_days"], cfg["horizon_days"]
    ok = orders[orders["status"].isin(cfg["ok_statuses"])]
    dt, ids = ok["order_dt"], ok["client_id"]
    starts = pd.date_range(dt.min() + pd.Timedelta(days=w), pd.Timestamp(cutoff) - pd.Timedelta(days=h), freq="MS")
    result = []
    for d in starts[-months:]:
        active = set(ids[(dt >= d - pd.Timedelta(days=w)) & (dt < d)])
        if not active:
            continue
        came_back = set(ids[(dt >= d) & (dt < d + pd.Timedelta(days=h))])
        result.append({
            "label": f"{MONTHS_SHORT[d.month - 1]} {str(d.year)[2:]}",
            "clients": len(active),
            "share": len(active - came_back) / len(active),
        })
    return result


def _pct(x: float) -> str:
    # 0.494 -> «49,4%»
    return f"{x * 100:.1f}%".replace(".", ",")


def _num(x: float) -> str:
    # 0.8123 -> «0,81»
    return f"{x:.2f}".replace(".", ",")


def _thin(df: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    # Оставляем не больше n точек кривой, чтобы не гонять по сети тысячи значений
    if len(df) <= n:
        return df
    return df.iloc[np.linspace(0, len(df) - 1, n).astype(int)]


def model_quality(bundle: dict, cfg: dict) -> dict:
    # Всё для вкладки «О модели». Метрики и графики считаются по сохранённым прогнозам на тесте
    # при пороге «средний риск», поэтому при смене порога в конфиге переобучать модель не нужно
    thr = cfg["risk"]["medium_threshold"]
    y, p = np.asarray(bundle["y_test"]), np.asarray(bundle["p_test"])
    m = evaluate(y, p, thr)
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
        {"metric": "PR-AUC", "value": _num(m["pr_auc"]),
         "meaning": f"Качество поиска уходящих клиентов, когда их мало. Если выбирать клиентов наугад, "
                    f"получится {_num(m['churn_rate'])}, чем выше, тем лучше"},
    ]
    note = f"Показатели посчитаны для клиентов с вероятностью оттока от {thr:.0%} (средний и высокий риск)"

    # Кривые качества
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    roc = _thin(pd.DataFrame({"fpr": fpr, "tpr": tpr}))
    pr = _thin(pd.DataFrame({"recall": rec, "precision": prec}))

    # Матрица ошибок при пороге «средний риск»
    tn, fp, fn, tp = confusion_matrix(y, p >= thr).ravel()

    # Калибровка: по десяти группам клиентов сравниваем среднюю вероятность модели и фактическую долю ушедших
    groups = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    calib = pd.DataFrame({"predicted": p, "actual": y}).groupby(groups.to_numpy()).mean().reset_index(drop=True)

    importance = bundle.get("importance") or {"method": "", "items": [], "beeswarm": []}
    top = [{"name": FEATURE_LABELS.get(r["feature"], r["feature"]), "share": r["share"]}
           for r in importance["items"][:10]]
    swarm = [{"name": FEATURE_LABELS.get(s["feature"], s["feature"]), "points": s["points"]}
             for s in importance.get("beeswarm", [])]
    return {
        "note": note,
        "rows": rows,
        "roc": roc.round(4).to_dict("records"),
        "pr": pr.round(4).to_dict("records"),
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "threshold": thr},
        "calibration": calib.round(4).to_dict("records"),
        "importance": {"method": importance["method"], "items": top},
        "beeswarm": swarm,
    }


# Объяснитель SHAP строится долго, поэтому держим его в памяти, пока работает сервер
_EXPLAINERS: dict = {}


def _fmt_value(x: float) -> str:
    # 42.0 -> «42», 0.4567 -> «0,46»
    return f"{x:.0f}" if abs(x - round(x)) < 0.005 or abs(x) >= 100 else f"{x:.2f}".replace(".", ",")


def explain_client(bundle: dict, client: pd.DataFrame, base: float) -> dict:
    # Почему у клиента такой риск. SHAP считается на модели до калибровки, поэтому вклады пересчитываем
    # пропорционально так, чтобы сумма вкладов равнялась разнице между вероятностью клиента и средней
    # вероятностью по файлу (base). Показываем пять самых сильных признаков, остальные сводим в одну строку
    if "base" not in bundle:
        raise ValueError("Модель обучена по старой схеме. Выполните: python -m churn.cli train --data <файл>")
    if bundle["name"] not in ("RandomForest", "CatBoost"):
        raise ValueError("Объяснение по клиенту доступно для моделей на деревьях")
    features = bundle["features"]
    if any(f not in client.columns for f in features):
        raise ValueError("Для этого запуска нет данных для объяснения")
    x = client[features].astype(float).reset_index(drop=True)

    key = bundle["trained_at"]
    if key not in _EXPLAINERS:
        _EXPLAINERS[key] = shap_explainer(bundle["base"])
    raw = shap_values(_EXPLAINERS[key], x)[0]

    proba = float(client["churn_proba"].iloc[0])
    shift = proba - base
    total = raw.sum()
    # Если пересчёт получается слишком резким (SHAP и калибровка сильно расходятся), вклады не трогаем,
    # а разницу уносит строка «Остальные признаки»
    ratio = shift / total if abs(total) > 1e-6 else 0.0
    scale = ratio if 0.25 <= ratio <= 4 else 1.0
    contrib = raw * scale

    order = np.argsort(-np.abs(contrib))
    items = [{"name": f"{FEATURE_LABELS.get(features[i], features[i])}: {_fmt_value(float(x.iloc[0, i]))}",
              "delta": round(float(contrib[i]), 4)} for i in order]
    # Поправка калибровки: то, чего не хватает, чтобы сумма всех вкладов точно равнялась итогу
    other = round(shift - sum(r["delta"] for r in items), 4)
    return {"base": round(base, 4), "total": round(proba, 4), "items": items, "other": other}
