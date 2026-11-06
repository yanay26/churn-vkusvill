# Сервер FastAPI: вход, расчёт, история запусков, скачивание результатов
# Запуск: uvicorn churn.api.main:app --reload
# Документация и проверка в браузере: http://127.0.0.1:8000/docs
import json
from datetime import datetime
from functools import lru_cache

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from churn import __version__
from churn.api.deps import create_access_token, get_current_user, get_db
from churn.config import load_config, resolve_path
from churn.core.scoring import load_bundle
from churn.core.results import model_quality
from churn.core.service import run_scoring
from churn.db import crud
from churn.db.models import Run, User
from churn.domain.schema import SchemaError, read_table

app = FastAPI(title="Прогноз оттока клиентов", version=__version__)
cfg = load_config()


@lru_cache
def get_bundle() -> dict:
    # Обученная модель. Читается с диска один раз и держится в памяти,
    # поэтому после переобучения сервер нужно перезапустить
    path = resolve_path(cfg, "models") / "model.joblib"
    if not path.exists():
        raise HTTPException(503, "Модель не обучена. Выполните: python -m churn.cli train --data <файл>")
    return load_bundle(path)


def records(df: pd.DataFrame) -> list:
    # Таблица в список словарей, чтобы её можно было отдать как JSON
    return json.loads(df.to_json(orient="records", force_ascii=False))


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/auth/login")
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    # Проверяем логин и пароль, в ответ выдаём токен
    user = crud.authenticate(db, form.username, form.password)
    if not user:
        raise HTTPException(401, "Неверный логин или пароль")
    return {"access_token": create_access_token(user.username), "token_type": "bearer",
            "username": user.username, "role": user.role}


@app.get("/auth/me")
def me(user: User = Depends(get_current_user)):
    return {"username": user.username, "role": user.role}


@app.get("/model")
def model_info(user: User = Depends(get_current_user)):
    # Сведения о модели для вкладки «О модели»
    bundle = get_bundle()
    if "p_test" not in bundle:
        raise HTTPException(503, "Модель обучена по старой схеме. Выполните: python -m churn.cli train --data <файл>")
    trained = datetime.fromisoformat(bundle["trained_at"]).strftime("%d.%m.%Y %H:%M")
    return {"name": bundle["name"], "trained_at": trained, **model_quality(bundle, cfg)}


@app.post("/runs")
def create_run(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Новый расчёт: читаем файл, считаем риск, сохраняем результат и запись в историю
    bundle = get_bundle()
    try:
        raw = read_table(file.file, file.filename)
        res = run_scoring(raw, bundle, cfg, db, user, file.filename)
    except (SchemaError, ValueError) as e:
        raise HTTPException(422, str(e))
    db.commit()
    return {"run_id": res["run_id"], "info": res["info"], "cards": res["cards"],
            "reasons": records(res["reasons"]), "top": records(res["top"])}


@app.get("/runs")
def runs_history(limit: int = 50, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # История запусков: аналитик видит свои, админ все (фильтр в crud.list_runs)
    return [
        {"id": r.id, "created_at": r.created_at.isoformat(timespec="seconds"), "username": r.user.username,
         "file_name": r.file_name, "cutoff": r.cutoff, "model_name": r.model_name,
         "n_clients": r.n_clients, "n_high": r.n_high, "n_medium": r.n_medium, "n_low": r.n_low}
        for r in crud.list_runs(db, user, limit)
    ]


@app.get("/runs/{run_id}/download")
def download(run_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # Полный список запуска. Чужой запуск может скачать только админ
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "Запуск не найден")
    if user.role != "admin" and run.user_id != user.id:
        raise HTTPException(403, "Это запуск другого пользователя")
    if not run.result_path:
        raise HTTPException(404, "Файл результатов не сохранён")
    return FileResponse(run.result_path, media_type="text/csv", filename=f"churn_run_{run.id}.csv")