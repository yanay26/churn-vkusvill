# Загрузка настроек из config/default.yaml
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # корень проекта (папка churn-vkusvill)
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


# Читает файл настроек и возвращает словарь
def load_config(path=None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Путь из раздела paths конфига
def resolve_path(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p