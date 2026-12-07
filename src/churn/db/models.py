# Таблицы базы данных: роли, пользователи, модели, запуски и публикации
# (соответствуют логической модели данных IDEF1X)
from datetime import datetime
from typing import Optional

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# Общий родитель для всех таблиц
class Base(DeclarativeBase):
    pass


# Роли: analyst, manager, admin. Описание объясняет, что роли разрешено
class Role(Base):
    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(16), unique=True)
    description: Mapped[str] = mapped_column(String(255), default="")


# Пользователи. Пароль хранится только в виде хеша
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    role_id: Mapped[int] = mapped_column(ForeignKey("roles.id"))
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(default=True)  # False = доступ отключён
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)

    role_ref: Mapped[Role] = relationship(lazy="joined")

    # Название роли (analyst, manager, admin): так проверяются права во всём коде
    @property
    def role(self) -> str:
        return self.role_ref.name


# Обученные модели. Действующая модель одна, ею строятся новые запуски
class Model(Base):
    __tablename__ = "models"

    id: Mapped[int] = mapped_column(primary_key=True)
    trained_at: Mapped[datetime] = mapped_column(default=datetime.now)
    algorithm: Mapped[str] = mapped_column(String(64))            # LogisticRegression, RandomForest или CatBoost
    balancing: Mapped[Optional[str]] = mapped_column(String(16))  # как учтён дисбаланс классов
    threshold: Mapped[Optional[float]] = mapped_column()          # порог классификации
    pr_auc: Mapped[Optional[float]] = mapped_column()
    roc_auc: Mapped[Optional[float]] = mapped_column()
    is_active: Mapped[bool] = mapped_column(default=False)


# Запуски: кто, когда и с каким итогом считал риск оттока.
# Список клиентов с вероятностями лежит в файлах (папка runs/run_00001 и т.д.), в базе только итоги
class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    model_id: Mapped[Optional[int]] = mapped_column(ForeignKey("models.id"))
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)
    file_name: Mapped[Optional[str]] = mapped_column(String(255))
    cutoff: Mapped[Optional[str]] = mapped_column(String(10))  # дата среза ГГГГ-ММ-ДД
    n_clients: Mapped[int] = mapped_column(default=0)
    n_high: Mapped[int] = mapped_column(default=0)    # клиентов высокого риска
    n_medium: Mapped[int] = mapped_column(default=0)  # среднего
    n_low: Mapped[int] = mapped_column(default=0)     # низкого
    result_path: Mapped[Optional[str]] = mapped_column(String(500))  # путь к файлу с полным списком

    user: Mapped[User] = relationship(lazy="joined")
    model: Mapped[Optional[Model]] = relationship(lazy="joined")
    publication: Mapped[Optional["Publication"]] = relationship(
        back_populates="run", lazy="joined", cascade="all, delete-orphan", uselist=False)

    # Название алгоритма, которым построен запуск
    @property
    def model_name(self) -> Optional[str]:
        return self.model.algorithm if self.model else None

    @property
    def published(self) -> bool:
        return self.publication is not None


# Публикация запуска для менеджеров. Есть запись, значит запуск опубликован.
# Ключ совпадает с номером запуска: каждый запуск публикуется не более одного раза
class Publication(Base):
    __tablename__ = "publications"

    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    published_at: Mapped[datetime] = mapped_column(default=datetime.now)

    run: Mapped[Run] = relationship(back_populates="publication")
    user: Mapped[User] = relationship(lazy="joined")
