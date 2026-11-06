# Один запуск системы: проверка данных -> скоринг -> сводка -> сохранение -> запись в историю
import pandas as pd
from sqlalchemy.orm import Session

from churn.config import resolve_path
from churn.core.results import display_table, group_counts, reason_counts_high, to_csv_bytes, top_n
from churn.core.scoring import score_orders
from churn.db import crud
from churn.db.models import User
from churn.domain.schema import validate_orders


def run_scoring(raw: pd.DataFrame, bundle: dict, cfg: dict, session: Session, user: User,
                file_name: str) -> dict:
    # Проверяем файл и убираем брак, report хранит, сколько строк отброшено
    orders, report = validate_orders(raw, cfg)

    # Дату среза пользователь не выбирает: это день после последнего заказа в файле
    scored = score_orders(orders, bundle, cfg)
    if scored.empty:
        raise ValueError(f"В файле нет клиентов с заказами за последние {cfg['active_window_days']} дней")

    cards = group_counts(scored)
    counts = {g: v["clients"] for g, v in cards["groups"].items()}

    # Сначала запись в историю (она даёт номер запуска), потом файл с полным списком
    cutoff = orders["order_dt"].max().normalize() + pd.Timedelta(days=1)
    run = crud.add_run(session, user, file_name, cutoff, bundle["name"], counts)
    out_dir = resolve_path(cfg, "runs") / f"run_{run.id:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scored.csv"
    path.write_bytes(to_csv_bytes(display_table(scored, cfg)))
    run.result_path = str(path)

    # Строка с итогами загрузки над карточками
    info = {
        "orders": report["rows_out"],
        "clients": report["clients"],
        "date_min": pd.Timestamp(report["date_min"]).strftime("%d.%m.%Y"),
        "date_max": pd.Timestamp(report["date_max"]).strftime("%d.%m.%Y"),
        "dropped": report["rows_in"] - report["rows_out"],
    }

    # На экран отдаём карточки, данные для графика и первые клиенты для таблицы
    return {
        "run_id": run.id,
        "info": info,
        "cards": cards,
        "reasons": reason_counts_high(scored),
        "top": display_table(top_n(scored, cfg["top_n_default"]), cfg),
    }