# Операции с базой: пользователи и запуски
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from churn.db.models import Run, User
from churn.db.security import hash_password, verify_password

ROLES = ("analyst", "admin")
MIN_PASSWORD_LEN = 8


# Создаёт пользователя после проверок: логин не пустой, роль допустимая, пароль не короче 8, логин свободен
def create_user(session: Session, username: str, password: str, role: str = "analyst") -> User:
    username = username.strip()
    if not username:
        raise ValueError("Пустой логин")
    if role not in ROLES:
        raise ValueError(f"Роль должна быть одной из: {', '.join(ROLES)}")
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Пароль должен быть не короче {MIN_PASSWORD_LEN} символов")
    if session.scalar(select(User).where(User.username == username)):
        raise ValueError(f"Пользователь «{username}» уже существует")
    user = User(username=username, password_hash=hash_password(password), role=role)
    session.add(user)
    session.flush()
    return user


# Находит пользователя по логину, если его нет, вернёт None
def get_user(session: Session, username: str) -> Optional[User]:
    return session.scalar(select(User).where(User.username == username))


# Проверяет логин и пароль. Вернёт пользователя, если всё верно и он не отключён, иначе None
def authenticate(session: Session, username: str, password: str) -> Optional[User]:
    user = get_user(session, username)
    if user and user.is_active and verify_password(password, user.password_hash):
        return user
    return None


# Список всех пользователей (для команды list-users)
def list_users(session: Session) -> list[User]:
    return list(session.scalars(select(User).order_by(User.id)))


# Записывает в историю краткие итоги запуска.
# counts: сколько клиентов в каждой группе, например {'высокий': 10, 'средний': 20, 'низкий': 100}
def add_run(session: Session, user: User, file_name: str, cutoff, model_name: str,
            counts: dict, result_path: str = "") -> Run:
    run = Run(
        user_id=user.id,
        file_name=file_name,
        cutoff=str(cutoff)[:10],
        model_name=model_name,
        n_clients=sum(counts.values()),
        n_high=counts.get("высокий", 0),
        n_medium=counts.get("средний", 0),
        n_low=counts.get("низкий", 0),
        result_path=result_path,
    )
    session.add(run)
    session.flush()
    return run


# Список запусков, сначала новые. Аналитик видит только свои, администратор все
def list_runs(session: Session, user: User, limit: int = 50) -> list[Run]:
    query = select(Run).order_by(Run.id.desc()).limit(limit)
    if user.role != "admin":
        query = query.where(Run.user_id == user.id)
    return list(session.scalars(query))