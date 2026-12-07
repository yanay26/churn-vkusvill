# Подключение к базе данных
import os
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from churn.config import ROOT  # при импорте config читается файл .env
from churn.db.models import Base


# Адрес базы из CHURN_DB_URL в .env, а если он не задан, то файл data/churn.db (SQLite)
def get_db_url() -> str:
    return os.getenv("CHURN_DB_URL") or f"sqlite:///{ROOT / 'data' / 'churn.db'}"


# Подключение к базе, создаётся один раз и дальше переиспользуется
@lru_cache
def get_engine():
    url = get_db_url()
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = f"sqlite:///{ROOT / url.removeprefix('sqlite:///')}"  # относительный путь считаем от корня проекта
    (ROOT / "data").mkdir(exist_ok=True)
    return create_engine(url)


# Создаёт таблицы, если их ещё нет, и записывает роли.
# Выполняется один раз за запуск программы
@lru_cache
def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(engine)
    from churn.db.crud import ensure_roles
    with sessionmaker(bind=engine)() as session:
        ensure_roles(session)
        session.commit()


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
