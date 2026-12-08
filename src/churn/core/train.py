# Обучение и сравнение моделей с проверкой по времени
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn.domain.features import FEATURE_COLUMNS, build_features
from churn.core.scoring import PROBA_MAX, PROBA_MIN
from churn.domain.labels import make_labels


def make_cutoffs(orders: pd.DataFrame, cfg: dict) -> list:
    # Даты среза с шагом cutoff_step_days.
    # Первая дата: истории хватает на два окна. Последняя: данных хватает на самый длинный личный срок вперёд
    first = orders["order_dt"].min().normalize() + pd.Timedelta(days=2 * cfg["active_window_days"])
    last = orders["order_dt"].max().normalize() - pd.Timedelta(days=cfg["horizon_max_days"])
    return list(pd.date_range(first, last, freq=f"{cfg['cutoff_step_days']}D"))


def split_cutoffs(cutoffs: list, cfg: dict) -> dict:
    # Делим даты по времени: train раньше val, val раньше test.
    # Даты, у которых окно оттока заходит в следующую выборку, убираем, чтобы не подсматривать вперёд
    if len(cutoffs) < 6:
        raise ValueError(f"Мало дат среза ({len(cutoffs)}): нужна история минимум на 6 месяцев сверх окон")
    h = pd.Timedelta(days=cfg["horizon_max_days"])
    # Окно оттока клиента может быть длиной до h, поэтому в проверочную часть берём только даты,
    # чьё окно целиком заканчивается до теста, а в обучение только те, чьё окно заканчивается до проверки
    test = cutoffs[-2:]
    val = [c for c in cutoffs[:-2] if c + h <= test[0]][-2:]
    train = [c for c in cutoffs[:-2] if c + h <= val[0]]
    return {"train": train, "val": val, "test": test}


def build_dataset(orders: pd.DataFrame, cutoffs: list, cfg: dict) -> pd.DataFrame:
    # Признаки и метка оттока по всем датам среза. Одна строка = один клиент на одну дату
    parts = []
    for c in cutoffs:
        f = build_features(orders, c, cfg)
        if f.empty:
            continue
        f["churn"] = make_labels(orders, c, cfg, f.index, f["mean_gap_days"]).to_numpy()
        f["cutoff"] = c
        parts.append(f.reset_index())
    return pd.concat(parts, ignore_index=True)


def _models(cfg: dict) -> dict:
    # Три модели для сравнения. Веса классов выровнены, потому что уходящих клиентов меньше
    seed = cfg["seed"]
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        ),
        "CatBoost": CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.05, auto_class_weights="Balanced",
            random_seed=seed, verbose=0, allow_writing_files=False,
        ),
    }


def best_f1_threshold(y, p) -> float:
    # Порог вероятности, при котором F1 самый высокий (подбираем на валидации)
    grid = np.unique(np.quantile(p, np.linspace(0.05, 0.95, 91)))
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y, p, threshold: float) -> dict:
    # Все метрики качества за один раз. Precision, recall и F1 зависят от порога, ROC-AUC и PR-AUC нет
    pred = p >= threshold
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "churn_rate": float(np.mean(y)),
    }


def shap_explainer(model):
    # Объяснитель SHAP для деревьев: показывает, насколько каждый признак сдвинул ответ модели
    import shap
    return shap.TreeExplainer(model)


def shap_values(explainer, X: pd.DataFrame) -> np.ndarray:
    # Вклады признаков в ответ модели по классу «уйдёт»: массив «клиенты x признаки».
    # Разные версии shap отдают ответ в разной форме, приводим к одной
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.shape != X.shape:
        raise ValueError("SHAP вернул неожиданную форму ответа")
    return values


def feature_importance(model, name: str, X: pd.DataFrame, y, seed: int, log=print) -> dict:
    # Какие признаки сильнее всего влияют на прогноз. Для деревьев считаем SHAP (средний вклад признака
    # в ответ модели) и сохраняем точки для графика beeswarm. Для остальных моделей или при ошибке
    # берём перестановочную важность, тогда beeswarm не рисуем
    sample = X.sample(min(len(X), 2000), random_state=seed)
    beeswarm = []
    try:
        if name not in ("RandomForest", "CatBoost"):
            raise ValueError("SHAP считаем только для деревьев")
        values = shap_values(shap_explainer(model), sample)
        importance, method = np.abs(values).mean(axis=0), "SHAP"
        # Для beeswarm берём десять главных признаков и 200 клиентов. Значение признака храним
        # как место среди остальных клиентов (от 0 до 1), так его проще красить от синего к красному
        top = np.argsort(-importance)[:10]
        picked = np.random.default_rng(seed).choice(len(sample), min(200, len(sample)), replace=False)
        for j in top:
            rank = sample.iloc[:, j].rank(pct=True).to_numpy()
            points = [[round(float(values[i, j]), 4), round(float(rank[i]), 3)] for i in picked]
            beeswarm.append({"feature": X.columns[j], "points": points})
    except Exception as e:
        log(f"SHAP не использован ({e}), считаем перестановочную важность")
        idx = sample.index
        result = permutation_importance(model, sample, pd.Series(y, index=X.index).loc[idx],
                                        scoring="average_precision", n_repeats=3, random_state=seed)
        importance, method = np.clip(result.importances_mean, 0, None), "перестановка признаков"
    total = float(importance.sum()) or 1.0
    items = [{"feature": f, "share": float(v) / total} for f, v in zip(X.columns, importance)]
    items.sort(key=lambda r: r["share"], reverse=True)
    return {"method": method, "items": items, "beeswarm": beeswarm}


def train_and_compare(orders: pd.DataFrame, cfg: dict, out_dir=None, log=print) -> dict:
    # Обучает три модели, выбирает лучшую по PR-AUC на валидации, калибрует её
    # и считает метрики на тесте
    cutoffs = make_cutoffs(orders, cfg)
    split = split_cutoffs(cutoffs, cfg)
    data = {k: build_dataset(orders, v, cfg) for k, v in split.items()}
    for k, v in data.items():
        log(f"{k}: {len(v)} строк, доля оттока {v['churn'].mean():.1%}")

    X = {k: v[FEATURE_COLUMNS] for k, v in data.items()}
    y = {k: v["churn"].to_numpy() for k, v in data.items()}

    # Обучаем каждую модель и считаем метрики на валидации и на тесте
    rows, fitted, compare = [], {}, {}
    for name, model in _models(cfg).items():
        log(f"обучение: {name}")
        model.fit(X["train"], y["train"])
        p_val = model.predict_proba(X["val"])[:, 1]
        thr = best_f1_threshold(y["val"], p_val)
        p_test = model.predict_proba(X["test"])[:, 1]
        val_m = evaluate(y["val"], p_val, thr)
        test_m = evaluate(y["test"], p_test, thr)
        rows.append({"model": name, "threshold": thr,
                     **{f"val_{k}": v for k, v in val_m.items()},
                     **{f"test_{k}": v for k, v in test_m.items()}})
        fitted[name] = (model, thr)
        # Прогнозы на тесте сохраняем, чтобы вкладка «О модели» сравнивала все три модели без переобучения
        compare[name] = {"p": p_test.astype("float32"), "thr": thr}

    # Лучшая модель: первая в таблице, отсортированной по PR-AUC на валидации
    table = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    best_name = table.loc[0, "model"]
    model, _ = fitted[best_name]

    # Калибровка: замораживаем обученную модель и на валидации учим пересчёт оценок в вероятности
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=cfg["calibration"]["method"])
    calibrated.fit(X["val"], y["val"])
    p_test_cal = np.clip(calibrated.predict_proba(X["test"])[:, 1], PROBA_MIN, PROBA_MAX)
    # Проверка калибровки: средняя вероятность должна быть близка к фактической доле оттока
    p_test_raw = model.predict_proba(X["test"])[:, 1]
    log(f"доля оттока на тесте: {y['test'].mean():.1%}")
    log(f"средняя вероятность до калибровки: {p_test_raw.mean():.1%}, после: {p_test_cal.mean():.1%}")

    # Рабочая модель для прогноза: калибровку переучиваем на валидации и тесте вместе,
    # потому что тест ближе к «сегодня». Метрики на тесте считались до этого шага, поэтому остаются честными
    X_known = pd.concat([X["val"], X["test"]])
    y_known = np.concatenate([y["val"], y["test"]])
    final = CalibratedClassifierCV(FrozenEstimator(model), method=cfg["calibration"]["method"])
    final.fit(X_known, y_known)

    # Важность признаков считаем на тестовых данных
    importance = feature_importance(model, best_name, X["test"], y["test"], cfg["seed"], log)
    log(f"важность признаков ({importance['method']}): "
        + ", ".join(f"{r['feature']} {r['share']:.0%}" for r in importance["items"][:3]))

    # Метрики на тесте при пороге «средний риск» из конфига, их увидит аналитик
    zone = evaluate(y["test"], p_test_cal, cfg["risk"]["medium_threshold"])
    log(f"при пороге {cfg['risk']['medium_threshold']:.0%}: precision {zone['precision']:.1%}, "
        f"recall {zone['recall']:.1%}, f1 {zone['f1']:.2f}, roc_auc {zone['roc_auc']:.2f}")

    # Всё, что нужно приложению, складываем в один набор.
    # y_test и p_test сохраняем, чтобы метрики на вкладке «О модели» считались без переобучения
    result = {
        "table": table,
        "best": best_name,
        "split": {k: [str(c.date()) for c in v] for k, v in split.items()},
        "bundle": {
            "model": final,          # модель с калибровкой: даёт вероятности оттока
            "base": model,           # та же модель без калибровки: нужна для SHAP по клиенту
            "name": best_name,
            "features": FEATURE_COLUMNS,
            "y_test": y["test"],
            "p_test": p_test_cal,
            "compare": compare,      # сырые прогнозы всех трёх моделей на тесте и их пороги
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "importance": importance,
        },
    }
    # Сохраняем модель и отчёты в папку models/
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(result["bundle"], out / "model.joblib")
        table.to_csv(out / "metrics.csv", index=False)
        report = {"best": best_name, "split": result["split"], "metrics": table.to_dict("records")}
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return result