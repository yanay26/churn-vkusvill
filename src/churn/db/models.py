# Таблицы базы данных: пользователи и история запусков
from datetime import datetime
from typing import Optional

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# Общий родитель для всех таблиц
class Base(DeclarativeBase):
    pass


# Таблица пользователей. Пароль хранится только в виде хеша
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16), default="analyst")  # analyst или admin
    is_active: Mapped[bool] = mapped_column(default=True)  # False = доступ отключён
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)

    runs: Mapped[list["Run"]] = relationship(back_populates="user")


# Таблица истории запусков: кто, когда и с каким итогом. Сам список клиентов лежит в файле result_path
class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    file_name: Mapped[Optional[str]] = mapped_column(String(255))
    cutoff: Mapped[Optional[str]] = mapped_column(String(10))  # дата среза ГГГГ-ММ-ДД
    model_name: Mapped[Optional[str]] = mapped_column(String(64))
    n_clients: Mapped[int] = mapped_column(default=0)
    n_high: Mapped[int] = mapped_column(default=0)    # клиентов высокого риска
    n_medium: Mapped[int] = mapped_column(default=0)  # среднего
    n_low: Mapped[int] = mapped_column(default=0)     # низкого
    result_path: Mapped[Optional[str]] = mapped_column(String(500))  # путь к файлу с полным списком

    user: Mapped["User"] = relationship(back_populates="runs")