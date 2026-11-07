# Один запуск системы: проверка данных -> скоринг -> сводка -> сохранение -> запись в историю
import joblib
import pandas as pd
from sqlalchemy.orm import Session

from churn.config import resolve_path
from churn.core.results import (display_table, forecast_next_period, group_counts, monthly_churn,
                                summary_cube, to_csv_bytes)
from churn.core.scoring import default_cutoff, score_orders
from churn.db import crud
from churn.db.models import User
from churn.domain.schema import validate_orders


def run_scoring(raw: pd.DataFrame, bundle: dict, cfg: dict, session: Session, user: User,
                file_name: str) -> dict:
    # Проверяем файл и убираем брак, report хранит, сколько строк отброшено
    orders, report = validate_orders(raw, cfg)

    # Дату среза пользователь не выбирает: это день после последнего заказа в файле
    cutoff = default_cutoff(orders)
    scored = score_orders(orders, bundle, cfg, cutoff)
    if scored.empty:
        raise ValueError(f"В файле нет клиентов с заказами за последние {cfg['active_window_days']} дней")

    counts = {g: v["clients"] for g, v in group_counts(scored)["groups"].items()}

    # Сначала запись в историю (она даёт номер запуска), потом файлы с полным списком
    run = crud.add_run(session, user, file_name, cutoff, bundle["name"], counts)
    out_dir = resolve_path(cfg, "runs") / f"run_{run.id:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scored.csv"
    path.write_bytes(to_csv_bytes(display_table(scored, cfg)))
    # Тот же список в рабочем виде: из него сервер отдаёт таблицу страницами с фильтрами
    joblib.dump(scored, out_dir / "scored.joblib")
    run.result_path = str(path)

    # Строка с итогами загрузки над карточками
    info = {
        "orders": report["rows_out"],
        "clients": report["clients"],
        "date_min": pd.Timestamp(report["date_min"]).strftime("%d.%m.%Y"),
        "date_max": pd.Timestamp(report["date_max"]).strftime("%d.%m.%Y"),
        "dropped": report["rows_in"] - report["rows_out"],
    }

    # На экран отдаём сводку (из неё считаются карточки, кольцо, признаки риска),
    # прогноз на ближайший месяц и фактический отток по прошлым месяцам. Сам список клиентов не отдаём
    return {
        "run_id": run.id,
        "info": info,
        "summary": summary_cube(scored),
        "forecast": forecast_next_period(scored, cfg, cutoff),
        "history": monthly_churn(orders, cfg, cutoff),
        "actions": cfg["actions"],
    }