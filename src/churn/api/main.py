# Сервер FastAPI: вход, расчёт, история запусков, скачивание результатов
# Запуск: uvicorn churn.api.main:app --reload
# Документация и проверка в браузере: http://127.0.0.1:8000/docs
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from churn import __version__
from churn.api.deps import create_access_token, get_current_user, get_db
from churn.config import load_config, resolve_path
from churn.core.scoring import load_bundle
from churn.core.results import display_table, explain_client, filter_scored, model_quality, to_csv_bytes, to_records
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
    # Сведения для страницы «О модели»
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
    return res


@app.get("/runs")
def runs_history(limit: int = 50, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # История запусков: аналитик видит свои, админ все (фильтр в crud.list_runs)
    return [
        {"id": r.id, "created_at": r.created_at.isoformat(timespec="seconds"), "username": r.user.username,
         "file_name": r.file_name, "cutoff": r.cutoff, "model_name": r.model_name,
         "n_clients": r.n_clients, "n_high": r.n_high, "n_medium": r.n_medium, "n_low": r.n_low}
        for r in crud.list_runs(db, user, limit)
    ]


def own_run(db: Session, run_id: int, user: User) -> Run:
    # Запуск по номеру. Чужой запуск может открыть только админ
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "Запуск не найден")
    if user.role != "admin" and run.user_id != user.id:
        raise HTTPException(403, "Это запуск другого пользователя")
    return run


@lru_cache(maxsize=4)
def load_scored(path: str) -> pd.DataFrame:
    # Полный список клиентов запуска. Держим в памяти несколько последних запусков,
    # чтобы листание страниц и фильтры не читали файл заново
    return joblib.load(path)


def run_scored(run: Run) -> pd.DataFrame:
    path = Path(run.result_path).with_name("scored.joblib") if run.result_path else None
    if path is None or not path.exists():
        raise HTTPException(404, "Для этого запуска нет данных для просмотра, скачайте файл целиком")
    return load_scored(str(path))


@app.get("/runs/{run_id}")
def run_result(run_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # Сохранённый результат запуска: так запуск открывается из истории без повторной загрузки файла
    run = own_run(db, run_id, user)
    path = Path(run.result_path).with_name("result.json") if run.result_path else None
    if path is None or not path.exists():
        raise HTTPException(404, "Этот запуск сделан в старой версии, открыть его нельзя. Файл можно скачать")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/clients/{client_id}/explain")
def run_explain(run_id: int, client_id: str, user: User = Depends(get_current_user),
                db: Session = Depends(get_db)):
    # Вклад признаков в риск одного клиента (waterfall)
    scored = run_scored(own_run(db, run_id, user))
    client = scored[scored["client_id"].astype(str) == client_id]
    if client.empty:
        raise HTTPException(404, "Клиент не найден в этом запуске")
    try:
        data = explain_client(get_bundle(), client, float(scored["churn_proba"].mean()))
    except ValueError as e:
        raise HTTPException(422, str(e))
    # Рекомендация для клиента: для низкого риска действие не нужно
    row = client.iloc[0]
    data["risk_group"] = row["risk_group"]
    data["reason"] = row["reason"]
    data["action"] = None if row["risk_group"] == "низкий" else cfg["actions"].get(row["reason"])
    return data


@app.get("/runs/{run_id}/clients")
def run_clients(
    run_id: int,
    client_type: str | None = None,
    risk_group: str | None = None,
    reason: str | None = None,
    q: str | None = None,
    page: int = 1,
    page_size: int = 30,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Одна страница таблицы клиентов с учётом фильтров. total нужен, чтобы показать число страниц
    run = own_run(db, run_id, user)
    part = filter_scored(run_scored(run), client_type, risk_group, reason, q)
    page = max(page, 1)
    page_size = min(max(page_size, 1), 200)
    rows = part.iloc[(page - 1) * page_size: page * page_size]
    return {"total": len(part), "rows": to_records(display_table(rows, cfg))}


@app.get("/runs/{run_id}/download")
def download(
    run_id: int,
    client_type: str | None = None,
    risk_group: str | None = None,
    reason: str | None = None,
    q: str | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Список запуска. Без фильтров отдаём готовый файл, с фильтрами собираем выбранных клиентов
    run = own_run(db, run_id, user)
    if any([client_type, risk_group, reason, q]):
        part = filter_scored(run_scored(run), client_type, risk_group, reason, q)
        return Response(to_csv_bytes(display_table(part, cfg)), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="churn_run_{run.id}_selected.csv"'})
    if not run.result_path:
        raise HTTPException(404, "Файл результатов не сохранён")
    return FileResponse(run.result_path, media_type="text/csv", filename=f"churn_run_{run.id}.csv")