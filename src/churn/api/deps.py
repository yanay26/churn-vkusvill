# Зависимости API: сессия базы, выдача и проверка токена
import os
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from churn.config import load_config
from churn.db import crud
from churn.db.models import User
from churn.db.session import session_scope

ALGORITHM = "HS256"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")


def get_secret() -> str:
    # Секретный ключ для подписи токенов берём из .env
    key = os.getenv("CHURN_SECRET_KEY")
    if not key or key.startswith("замените"):
        raise RuntimeError("Не задан CHURN_SECRET_KEY. Создайте файл .env (см. .env.example).")
    return key


def create_access_token(username: str) -> str:
    # Токен хранит имя пользователя и срок действия (из config/default.yaml)
    minutes = load_config()["auth"]["token_expire_minutes"]
    payload = {"sub": username, "exp": datetime.now(timezone.utc) + timedelta(minutes=minutes)}
    return jwt.encode(payload, get_secret(), algorithm=ALGORITHM)


def get_db():
    # Сессия базы на один запрос
    with session_scope() as session:
        yield session


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    # Проверяет токен и возвращает пользователя. Если токен плохой или пользователь отключён, ответ 401
    unauthorized = HTTPException(status_code=401, detail="Войдите заново: токен недействителен или истёк",
                                 headers={"WWW-Authenticate": "Bearer"})
    try:
        username = jwt.decode(token, get_secret(), algorithms=[ALGORITHM]).get("sub")
    except jwt.PyJWTError:
        raise unauthorized
    user = crud.get_user(db, username) if username else None
    if user is None or not user.is_active:
        raise unauthorized
    return user


def require_roles(*roles: str):
    # Пускает только пользователей с указанными ролями, остальным ответ 403
    def check(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status_code=403, detail="Недостаточно прав для этого действия")
        return user
    return check
