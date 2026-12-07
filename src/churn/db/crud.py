# Операции с базой: роли, пользователи, модели, запуски и публикация
from datetime import datetime
from typing import Optional

from sklearn.metrics import average_precision_score, roc_auc_score
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from churn.db.models import Model, Publication, Role, Run, User
from churn.db.security import hash_password, verify_password

# Роли системы и их описания (записываются в таблицу roles при первом запуске)
ROLE_DESCRIPTIONS = {
    "analyst": "Загружает заказы, строит прогноз и публикует запуски для менеджеров",
    "manager": "Работает с опубликованными запусками и выгружает списки клиентов",
    "admin": "Управляет пользователями и видит все запуски",
}
ROLES = tuple(ROLE_DESCRIPTIONS)
MIN_PASSWORD_LEN = 8


# Ошибка прав: действие этому пользователю не разрешено
class AccessError(Exception):
    pass


def check_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Пароль должен быть не короче {MIN_PASSWORD_LEN} символов")


# Роли

# Создаёт недостающие роли. Вызывается при подключении к базе
def ensure_roles(session: Session) -> None:
    have = set(session.scalars(select(Role.name)))
    for name, description in ROLE_DESCRIPTIONS.items():
        if name not in have:
            session.add(Role(name=name, description=description))
    session.flush()


# Роль по названию. Если такой нет, ошибка с перечнем допустимых
def get_role(session: Session, name: str) -> Role:
    role = session.scalar(select(Role).where(Role.name == name))
    if role is None:
        raise ValueError(f"Роль должна быть одной из: {', '.join(ROLES)}")
    return role


# Пользователи

# Создаёт пользователя после проверок: логин не пустой, роль допустимая, пароль не короче 8, логин свободен
def create_user(session: Session, username: str, password: str, role: str = "analyst") -> User:
    username = username.strip()
    if not username:
        raise ValueError("Пустой логин")
    role_obj = get_role(session, role)
    check_password(password)
    if get_user(session, username):
        raise ValueError(f"Пользователь «{username}» уже существует")
    user = User(username=username, password_hash=hash_password(password), role_ref=role_obj)
    session.add(user)
    session.flush()
    return user


# Находит пользователя по логину, если его нет, вернёт None
def get_user(session: Session, username: str) -> Optional[User]:
    return session.scalar(select(User).where(User.username == username))


def get_user_by_id(session: Session, user_id: int) -> Optional[User]:
    return session.get(User, user_id)


# Проверяет логин и пароль. Вернёт пользователя, если всё верно и он не отключён, иначе None
def authenticate(session: Session, username: str, password: str) -> Optional[User]:
    user = get_user(session, username)
    if user and user.is_active and verify_password(password, user.password_hash):
        return user
    return None


# Список всех пользователей (для команды list-users)
def list_users(session: Session) -> list[User]:
    return list(session.scalars(select(User).order_by(User.id)))


# Изменение пользователя администратором: роль, доступ, пароль.
# Себя отключить или лишить роли администратора нельзя, чтобы в системе всегда оставался администратор
def update_user(session: Session, admin: User, user: User, role: Optional[str] = None,
                is_active: Optional[bool] = None, password: Optional[str] = None) -> User:
    if user.id == admin.id and ((role and role != "admin") or is_active is False):
        raise ValueError("Нельзя отключить себя или снять с себя роль администратора")
    if role is not None:
        user.role_ref = get_role(session, role)
    if is_active is not None:
        user.is_active = is_active
    if password is not None:
        check_password(password)
        user.password_hash = hash_password(password)
    session.flush()
    return user


# Модели

# Записывает новую обученную модель и делает её действующей, прежняя перестаёт быть действующей
def add_model(session: Session, algorithm: str, balancing: Optional[str], threshold: Optional[float],
              pr_auc: Optional[float], roc_auc: Optional[float], trained_at: Optional[datetime] = None) -> Model:
    session.execute(update(Model).values(is_active=False))
    model = Model(algorithm=algorithm, balancing=balancing, threshold=threshold, pr_auc=pr_auc,
                  roc_auc=roc_auc, trained_at=trained_at or datetime.now(), is_active=True)
    session.add(model)
    session.flush()
    return model


def list_models(session: Session) -> list[Model]:
    return list(session.scalars(select(Model).order_by(Model.id.desc())))


# Сведения об обученной модели из bundle (файл model.joblib): алгоритм, порог и метрики на тесте
def model_values(bundle: dict) -> dict:
    y = bundle["y_test"]
    saved = bundle["compare"][bundle["name"]]
    return {"algorithm": bundle["name"], "balancing": "class_weight", "threshold": float(saved["thr"]),
            "pr_auc": float(average_precision_score(y, saved["p"])), "roc_auc": float(roc_auc_score(y, saved["p"])),
            "trained_at": datetime.fromisoformat(bundle["trained_at"])}


# Находит в таблице models запись об обученной модели или создаёт её. Найденная запись становится действующей.
# Так запуск всегда привязан к той модели, которой он посчитан
def register_model(session: Session, bundle: dict) -> Model:
    values = model_values(bundle)
    model = session.scalar(select(Model).where(Model.trained_at == values["trained_at"]))
    if model is None:
        return add_model(session, **values)
    if not model.is_active:
        session.execute(update(Model).values(is_active=False))
        model.is_active = True
        session.flush()
    return model


# Запуски

# Записывает в историю краткие итоги запуска.
# counts: сколько клиентов в каждой группе, например {'высокий': 10, 'средний': 20, 'низкий': 100}
def add_run(session: Session, user: User, model: Optional[Model], file_name: str, cutoff,
            counts: dict, result_path: str = "") -> Run:
    run = Run(
        user_id=user.id,
        model_id=model.id if model else None,
        file_name=file_name,
        cutoff=str(cutoff)[:10],
        n_clients=sum(counts.values()),
        n_high=counts.get("высокий", 0),
        n_medium=counts.get("средний", 0),
        n_low=counts.get("низкий", 0),
        result_path=result_path,
    )
    session.add(run)
    session.flush()
    return run


# Список запусков, сначала новые.
# Администратор видит все, аналитик свои, менеджер только опубликованные
def list_runs(session: Session, user: User, limit: int = 50) -> list[Run]:
    query = select(Run).order_by(Run.id.desc()).limit(limit)
    if user.role == "manager":
        query = query.join(Publication)
    elif user.role != "admin":
        query = query.where(Run.user_id == user.id)
    return list(session.scalars(query).unique())


# Можно ли пользователю открыть запуск
def can_view(user: User, run: Run) -> bool:
    if user.role == "admin":
        return True
    if user.role == "manager":
        return run.published
    return run.user_id == user.id


# Публиковать и снимать с публикации может администратор и автор запуска (аналитик)
def can_publish(user: User, run: Run) -> bool:
    return user.role == "admin" or (user.role == "analyst" and run.user_id == user.id)


# Публикует запуск для менеджеров (publish=True) или снимает с публикации (publish=False).
# Публикация хранится отдельной записью: кто и когда опубликовал. Сами результаты запуска не меняются
def set_published(session: Session, user: User, run: Run, publish: bool) -> Run:
    if not can_publish(user, run):
        raise AccessError("Публиковать можно только свои запуски")
    if publish and run.publication is None:
        run.publication = Publication(user=user, published_at=datetime.now())
    elif not publish:
        run.publication = None
    session.flush()
    return run
