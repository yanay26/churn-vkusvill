# Подключение к базе данных
import os
from contextlib import contextmanager
from functools import lru_cache

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from churn.config import ROOT
from churn.db.models import Base

load_dotenv(ROOT / ".env")  # читает настройки из файла .env, если он есть


# Адрес базы из CHURN_DB_URL, а если он не задан, то файл data/churn.db (SQLite)
def get_db_url() -> str:
    return os.getenv("CHURN_DB_URL") or f"sqlite:///{ROOT / 'data' / 'churn.db'}"


# Подключение к базе, создаётся один раз и дальше переиспользуется
@lru_cache
def get_engine():
    (ROOT / "data").mkdir(exist_ok=True)
    return create_engine(get_db_url())


# Создаёт таблицы, если их ещё нет
def init_db() -> None:
    Base.metadata.create_all(get_engine())


# Сессия работы с базой: если всё прошло хорошо, изменения сохраняются, при ошибке откатываются
@contextmanager
def session_scope():
    init_db()
    session = sessionmaker(bind=get_engine(), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()