# Чтение и проверка выгрузки заказов
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Внутренние имена колонок. Названия в реальном файле задаются в config/default.yaml
REQUIRED = ["client_id", "order_dt", "amount", "channel", "is_express", "status"]
# Необязательные колонки: если есть в файле, система использует их для разрезов (округ Москвы)
OPTIONAL = ["district", "has_refund"]


# Файл не подходит: нет нужных колонок, формат не поддерживается или нет строк
class SchemaError(ValueError):
    pass


# Читает CSV, Parquet или Excel
#
# source: путь к файлу или загруженный файловый объект (тогда укажите name)
def read_table(source, name: str | None = None) -> pd.DataFrame:
    name = name or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".parquet":
            return pd.read_parquet(source)
        if suffix in (".xlsx", ".xls"):
            return pd.read_excel(source)
        if suffix in (".csv", ".txt", ""):
            # Разделитель (запятая или точка с запятой) определяется автоматически
            return pd.read_csv(source, sep=None, engine="python")
    except Exception as e:
        raise SchemaError(f"Не удалось прочитать файл «{name}»: {e}") from e
    raise SchemaError(f"Неподдерживаемый формат файла: {suffix}")


# Приводит колонки к внутренним именам и типам, убирает брак
#
# Возвращает (чистая таблица, отчёт о качестве). Исходную таблицу не меняет
def validate_orders(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    mapping = cfg["columns"]
    missing = [mapping[c] for c in REQUIRED if mapping[c] not in df.columns]
    if missing:
        raise SchemaError("В файле нет обязательных колонок: " + ", ".join(missing))

    extra = [c for c in OPTIONAL if mapping.get(c, c) in df.columns]
    out = df[[mapping[c] for c in REQUIRED] + [mapping.get(c, c) for c in extra]].copy()
    out.columns = REQUIRED + extra
    report = {"rows_in": int(len(out))}

    # Приведение типов; нечитаемые значения становятся пустыми и ниже отбрасываются
    out["order_dt"] = pd.to_datetime(out["order_dt"], errors="coerce")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    out["is_express"] = pd.to_numeric(out["is_express"], errors="coerce").fillna(0).astype(int)
    out["channel"] = out["channel"].astype("string").str.strip().str.lower()
    out["status"] = out["status"].astype("string").str.strip().str.lower()
    out["client_id"] = out["client_id"].astype("string").str.strip()
    if "has_refund" in out.columns:
        out["has_refund"] = pd.to_numeric(out["has_refund"], errors="coerce").fillna(0).clip(0, 1).astype(int)
    if "district" in out.columns:
        out["district"] = out["district"].astype("string").str.strip().fillna("Не определён")

    bad = out["client_id"].isna() | out["order_dt"].isna() | out["amount"].isna()
    report["dropped_missing"] = int(bad.sum())
    out = out[~bad]

    neg = out["amount"] < 0
    report["dropped_negative_amount"] = int(neg.sum())
    out = out[~neg]

    before = len(out)
    out = out.drop_duplicates()
    report["dropped_duplicates"] = int(before - len(out))

    if out.empty:
        raise SchemaError("После очистки в файле не осталось строк")

    out = out.sort_values(["client_id", "order_dt"]).reset_index(drop=True)
    ok = out["status"].isin(cfg["ok_statuses"])
    report.update(
        rows_out=int(len(out)),
        clients=int(out["client_id"].nunique()),
        ok_orders=int(ok.sum()),
        date_min=str(out["order_dt"].min()),
        date_max=str(out["order_dt"].max()),
    )
    return out, report