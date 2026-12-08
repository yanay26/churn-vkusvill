# Проверка системы: функциональные тесты по ролям, прогноз на прошедшем месяце и замер времени.
# Тесты идут через программный интерфейс сервера. Рабочая база и папка runs не трогаются:
# используются временная база и временная папка.
# Нужна обученная модель (python -m churn.cli train) и пакет httpx (pip install httpx).
# Запуск из корня проекта: python tests/system_check.py
# Итоги печатаются на экран и сохраняются в tests/results.md
import io
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="churn_test_"))
os.environ["CHURN_DB_URL"] = f"sqlite:///{TMP / 'test.db'}"  # отдельная база только для тестов
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from churn.api import main  # noqa: E402
from churn.core.scoring import default_cutoff  # noqa: E402
from churn.db import crud  # noqa: E402
from churn.db.session import session_scope  # noqa: E402
from churn.domain.labels import client_horizon, make_labels  # noqa: E402
from churn.domain.schema import read_table, validate_orders  # noqa: E402

main.cfg["paths"]["runs"] = str(TMP / "runs")  # результаты запусков тоже во временную папку
main.cfg["recommendations"]["provider"] = "rules"  # тесты не ходят в интернет к GigaChat
client = TestClient(main.app)
PASSWORD = "testpass123"
results = []  # (номер, проверка, ожидаемый результат, итог)
lines = []


def out(text=""):
    print(text)
    lines.append(text)


def check(name, expected, ok):
    n = f"Т{len(results) + 1:02d}"
    results.append((n, name, expected, "пройден" if ok else "НЕ ПРОЙДЕН"))
    print(f"{n} {'OK ' if ok else 'ОШИБКА'} {name}")


def token(username, password=PASSWORD):
    r = client.post("/auth/login", data={"username": username, "password": password})
    return r.json().get("access_token") if r.status_code == 200 else None


def auth(t):
    return {"Authorization": f"Bearer {t}"}


def upload(t, name, content: bytes):
    return client.post("/runs", headers=auth(t), files={"file": (name, content, "text/csv")})


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def timed(fn, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        r = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), r


def run():
    cfg = main.cfg
    window, horizon = cfg["active_window_days"], cfg["horizon_max_days"]

    # Пользователи для тестов
    with session_scope() as s:
        for name, role in [("t_admin", "admin"), ("t_analyst", "analyst"), ("t_analyst2", "analyst"),
                           ("t_manager", "manager"), ("t_blocked", "analyst")]:
            crud.create_user(s, name, PASSWORD, role)
        crud.get_user(s, "t_blocked").is_active = False
    main.get_bundle()

    # Файл заказов обрезаем так, чтобы после даты среза остался полный горизонт с известным фактом
    orders, _ = validate_orders(read_table(ROOT / "data" / "synthetic_orders.csv"), cfg)
    cut = orders["order_dt"].max().normalize() - pd.Timedelta(days=horizon)
    known = orders[orders["order_dt"] < cut]
    cutoff = default_cutoff(known)  # так система сама выберет дату среза для этого файла
    ids = known["client_id"].drop_duplicates().sample(1500, random_state=1)
    small = known[known["client_id"].isin(ids)]
    recent = small[small["order_dt"] >= cut - pd.Timedelta(days=window)]

    out("## Функциональное тестирование")
    # Личный срок клиента и метка оттока
    days = client_horizon([0, 5, 10, 34], cfg)
    check("Личный срок клиента по его интервалу", "Нет интервала 21, интервал 5 дней 21, 10 дней 30, 34 дня 90 (потолок)",
          list(days) == [21, 21, 30, 90])
    day0 = pd.Timestamp("2026-01-01")

    def label_for(first_return_day, gap):
        rows = pd.DataFrame({"client_id": ["a"], "order_dt": [day0 + pd.Timedelta(days=first_return_day)],
                             "status": ["completed"]})
        return int(make_labels(rows, day0, cfg, ["a"], [gap]).iloc[0])
    check("Редкий покупатель вернулся на 40-й день", "Не отток, интервал 34 дня даёт срок 90 дней", label_for(40, 34) == 0)
    check("Частый покупатель вернулся на 40-й день", "Отток, интервал 10 дней даёт срок 30 дней", label_for(40, 10) == 1)
    check("Клиент не вернулся", "Отток", int(make_labels(orders.head(0), day0, cfg, ["a"], [10]).iloc[0]) == 1)
    # Вход
    r = client.get("/health")
    check("Проверка работы сервера", "Ответ ok", r.status_code == 200 and r.json()["status"] == "ok")
    t_an = token("t_analyst")
    check("Вход с верным логином и паролем", "Выдан токен", t_an is not None)
    r = client.post("/auth/login", data={"username": "t_analyst", "password": "wrongpass"})
    check("Вход с неверным паролем", "Отказ, код 401", r.status_code == 401)
    check("Вход отключённого пользователя", "Отказ, код 401", token("t_blocked") is None)
    r = client.get("/runs")
    check("Запрос без токена", "Отказ, код 401", r.status_code == 401)
    r = client.get("/runs", headers=auth("abc.def.ghi"))
    check("Запрос с поддельным токеном", "Отказ, код 401", r.status_code == 401)

    t_an2, t_man, t_adm = token("t_analyst2"), token("t_manager"), token("t_admin")

    # Загрузка файла и расчёт
    r = upload(t_an, "orders.csv", csv_bytes(small))
    res = r.json() if r.status_code == 200 else {}
    ok = r.status_code == 200 and res["info"]["orders"] == len(small) and len(res["summary"]) > 0
    check("Расчёт по корректному файлу", f"Принято {len(small)} заказов, есть сводка и номер запуска", ok)
    rid = res.get("run_id")

    xlsx = io.BytesIO()
    recent.head(2000).to_excel(xlsx, index=False)
    r = client.post("/runs", headers=auth(t_an), files={"file": (
        "orders.xlsx", xlsx.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    check("Расчёт по файлу Excel", "Принято 2000 заказов", r.status_code == 200 and r.json()["info"]["orders"] == 2000)

    r = upload(t_an, "no_amount.csv", csv_bytes(recent.head(100).drop(columns=["amount"])))
    check("Файл без колонки суммы заказа", "Отказ, код 422, в сообщении название колонки",
          r.status_code == 422 and "amount" in r.json()["detail"])

    r = client.post("/runs", headers=auth(t_an), files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")})
    check("Файл неподдерживаемого формата", "Отказ, код 422", r.status_code == 422)

    dirty = recent.head(300).copy()
    dirty.loc[dirty.index[0:5], "amount"] = None       # 5 строк с пропусками
    dirty.loc[dirty.index[5:7], "amount"] = -100       # 2 строки с отрицательной суммой
    dirty = pd.concat([dirty, dirty.iloc[10:13]])      # 3 повтора
    r = upload(t_an, "dirty.csv", csv_bytes(dirty))
    ok = r.status_code == 200 and r.json()["info"]["dropped"] == 10
    check("Файл с пропусками, повторами и отрицательными суммами", "Отброшено 10 строк из 303", ok)

    r = upload(t_man, "orders.csv", csv_bytes(recent.head(500)))
    check("Загрузка файла менеджером", "Отказ, код 403", r.status_code == 403)

    # Таблица клиентов
    r = client.get(f"/runs/{rid}/clients", headers=auth(t_an), params={"risk_group": "высокий", "page_size": 200})
    rows = r.json()["rows"] if r.status_code == 200 else []
    ok = r.status_code == 200 and bool(rows) and all(x["Группа риска"] == "Высокий" for x in rows) \
        and all(x["Вероятность оттока, %"] >= cfg["risk"]["high_threshold"] * 100 - 0.05 for x in rows)
    check("Фильтр таблицы по группе риска", "Только клиенты высокого риска", ok)

    some_id = str(small["client_id"].iloc[0])
    r = client.get(f"/runs/{rid}/clients", headers=auth(t_an), params={"q": some_id})
    check("Поиск клиента по номеру", "Найден не больше одного клиента, номер совпадает",
          r.status_code == 200 and r.json()["total"] <= 1 and all(x["ID клиента"] == some_id for x in r.json()["rows"]))

    # Клиент: объяснение и рекомендация
    top = client.get(f"/runs/{rid}/clients", headers=auth(t_an), params={"risk_group": "высокий", "page_size": 1}).json()["rows"][0]
    cid = top["ID клиента"]
    r = client.get(f"/runs/{rid}/clients/{cid}/explain", headers=auth(t_an))
    e = r.json() if r.status_code == 200 else {}
    ok = r.status_code == 200 and abs(e["base"] + sum(i["delta"] for i in e["items"]) + e["other"] - e["total"]) < 1e-3
    check("Объяснение по клиенту", "Средний клиент плюс вклады признаков равны прогнозу клиента", ok)
    r = client.post(f"/runs/{rid}/clients/{cid}/recommendation", headers=auth(t_an))
    check("Рекомендация для клиента высокого риска", "Названо хотя бы одно действие",
          r.status_code == 200 and len(r.json()["actions"]) > 0)

    # Выгрузка
    r = client.get(f"/runs/{rid}/download", headers=auth(t_an), params={"risk_group": "высокий"})
    n_high = client.get(f"/runs/{rid}/clients", headers=auth(t_an), params={"risk_group": "высокий"}).json()["total"]
    table = pd.read_csv(io.BytesIO(r.content), sep=";", decimal=",", encoding="utf-8-sig") if r.status_code == 200 else pd.DataFrame()
    check("Выгрузка списка в CSV с фильтром", "Файл со всеми клиентами высокого риска", r.status_code == 200 and len(table) == n_high)
    r = client.get(f"/runs/{rid}/download", headers=auth(t_an))
    table = pd.read_csv(io.BytesIO(r.content), sep=";", decimal=",", encoding="utf-8-sig") if r.status_code == 200 else pd.DataFrame()
    n_all = client.get(f"/runs/{rid}/clients", headers=auth(t_an)).json()["total"]
    check("Выгрузка полного списка в CSV", "Строк столько же, сколько клиентов в таблице запуска",
          r.status_code == 200 and len(table) == n_all > 0)

    # Права доступа к запускам
    r = client.get(f"/runs/{rid}", headers=auth(t_an2))
    check("Открытие чужого запуска другим аналитиком", "Отказ, код 403", r.status_code == 403)
    r = client.get(f"/runs/{rid}", headers=auth(t_man))
    hist = client.get("/runs", headers=auth(t_man)).json()
    check("Менеджер до публикации", "Запуска нет в списке, открыть нельзя (403)",
          r.status_code == 403 and all(h["id"] != rid for h in hist))
    r = client.post(f"/runs/{rid}/publish", headers=auth(t_an2))
    check("Публикация чужого запуска", "Отказ, код 403", r.status_code == 403)
    r = client.post(f"/runs/{rid}/publish", headers=auth(t_man))
    check("Публикация менеджером", "Отказ, код 403", r.status_code == 403)
    r = client.post(f"/runs/{rid}/publish", headers=auth(t_an))
    r2 = client.get(f"/runs/{rid}", headers=auth(t_man))
    check("Публикация запуска автором", "Менеджер видит и открывает запуск", r.status_code == 200 and r2.status_code == 200)
    r = client.get(f"/runs/{rid}/download", headers=auth(t_man))
    check("Выгрузка CSV менеджером", "Файл выгружен", r.status_code == 200)
    client.post(f"/runs/{rid}/unpublish", headers=auth(t_an))
    r = client.get(f"/runs/{rid}", headers=auth(t_man))
    check("Снятие с публикации", "Менеджер снова не видит запуск (403)", r.status_code == 403)
    r = client.get(f"/runs/{rid}", headers=auth(t_adm))
    check("Просмотр любого запуска администратором", "Запуск открыт", r.status_code == 200)
    r = client.get("/model", headers=auth(t_man))
    check("Страница «О модели» для менеджера", "Отказ, код 403", r.status_code == 403)
    r = client.get("/model", headers=auth(t_an))
    check("Страница «О модели» для аналитика", "Сведения о сравниваемых моделях", r.status_code == 200 and len(r.json()["models"]) >= 2)

    # Пользователи
    r = client.get("/users", headers=auth(t_an))
    check("Раздел «Пользователи» для аналитика", "Отказ, код 403", r.status_code == 403)
    r = client.post("/users", headers=auth(t_adm), json={"username": "t_new", "password": PASSWORD, "role": "manager"})
    check("Добавление пользователя администратором", "Пользователь создан и может войти",
          r.status_code == 200 and token("t_new") is not None)
    r = client.post("/users", headers=auth(t_adm), json={"username": "t_new2", "password": "123", "role": "manager"})
    check("Пароль короче 8 символов", "Отказ, код 422", r.status_code == 422)
    r = client.post("/users", headers=auth(t_adm), json={"username": "t_new", "password": PASSWORD, "role": "manager"})
    check("Повторный логин", "Отказ, код 422", r.status_code == 422)
    users = {u["username"]: u["id"] for u in client.get("/users", headers=auth(t_adm)).json()}
    r = client.patch(f"/users/{users['t_admin']}", headers=auth(t_adm), json={"is_active": False})
    check("Отключение администратором самого себя", "Отказ, код 422", r.status_code == 422)
    t_new = token("t_new")
    client.patch(f"/users/{users['t_new']}", headers=auth(t_adm), json={"is_active": False})
    r = client.get("/runs", headers=auth(t_new))
    check("Работа с токеном после отключения", "Отказ, код 401", r.status_code == 401)
    r = client.patch(f"/users/{users['t_analyst2']}", headers=auth(t_adm), json={"role": "manager"})
    r2 = upload(t_an2, "a.csv", csv_bytes(recent.head(500)))
    check("Смена роли аналитика на менеджера", "Загрузка файла после смены роли запрещена (403)",
          r.status_code == 200 and r2.status_code == 403)

    passed = sum(1 for x in results if x[3] == "пройден")
    out(f"\nПройдено {passed} из {len(results)} проверок\n")
    out("| № | Проверка | Ожидаемый результат | Итог |")
    out("|---|---|---|---|")
    for row in results:
        out("| " + " | ".join(row) + " |")

    # Прогноз на прошедшем месяце: система видит файл до даты среза, факт берём из оставшейся части
    out("\n## Прогноз на прошедшем месяце (факт известен)")
    big_bytes = csv_bytes(known)
    start = time.perf_counter()
    r = upload(t_an, "history.csv", big_bytes)
    t_big = time.perf_counter() - start
    big_id = r.json()["run_id"]
    scored = joblib.load(TMP / "runs" / f"run_{big_id:05d}" / "scored.joblib")
    # Факт считаем так же, как метку при обучении: по личному сроку каждого клиента
    scored["fact"] = make_labels(orders, cutoff, cfg, scored["client_id"], scored["mean_gap_days"]).to_numpy()
    n, churned = len(scored), int(scored["fact"].sum())
    out(f"Дата среза: {cutoff:%d.%m.%Y}, срок для клиента от {cfg['horizon_days']} до {horizon} дней. Клиентов: {n}, фактически ушли: {churned} ({churned / n:.1%})")
    out(f"Ожидаемый отток по системе: {scored['churn_proba'].sum():.0f}")
    out("\n| Группа риска | Клиентов | Средняя вероятность | Фактически ушли |")
    out("|---|---|---|---|")
    for g in ["высокий", "средний", "низкий"]:
        part = scored[scored["risk_group"] == g]
        if len(part):
            out(f"| {g} | {len(part)} | {part['churn_proba'].mean():.1%} | {int(part['fact'].sum())} ({part['fact'].mean():.1%}) |")
    high = scored[scored["risk_group"] == "высокий"]
    out(f"\nВ группу высокого риска попали {int(high['fact'].sum())} из {churned} ушедших ({high['fact'].sum() / churned:.1%})")

    # Список, отсортированный по вероятности: что находит его первая десятая часть
    k = int(n * 0.10)
    top = scored.sort_values("churn_proba", ascending=False).head(k)
    hit = int(top["fact"].sum())
    out(f"\nПервые {k} клиентов списка (10 %): ушли {hit} ({hit / k:.1%}), это {hit / churned:.1%} всех ушедших. "
        f"При случайном выборе доля ушедших около {churned / n:.1%}")

    # Время операций
    out("\n## Время операций (медиана замеров)")
    t1, _ = timed(lambda: upload(t_an, "orders.csv", csv_bytes(small)))
    t2 = t_big
    client.get(f"/runs/{big_id}/clients", headers=auth(t_an))  # первая загрузка списка в память
    t3, _ = timed(lambda: client.get(f"/runs/{big_id}/clients", headers=auth(t_an), params={"risk_group": "высокий", "page": 2}))
    t4, _ = timed(lambda: client.get(f"/runs/{big_id}/clients/{cid_of(big_id, t_an)}/explain", headers=auth(t_an)))
    t5, _ = timed(lambda: client.get(f"/runs/{big_id}/download", headers=auth(t_an)), repeat=1)
    t6, _ = timed(lambda: client.post("/auth/login", data={"username": "t_analyst", "password": PASSWORD}))
    out("| Операция | Время, с |")
    out("|---|---|")
    for name, t in [("Вход в систему", t6), (f"Расчёт по файлу на {len(small):,} заказов".replace(",", " "), t1),
                    (f"Расчёт по файлу на {len(known):,} заказов".replace(",", " "), t2),
                    ("Страница таблицы клиентов с фильтром", t3), ("Объяснение по клиенту", t4),
                    (f"Выгрузка CSV на {n} клиентов", t5)]:
        out(f"| {name} | {t:.2f} |")

    out(f"\nКомпьютер: {platform.platform()}, {platform.processor() or platform.machine()}, Python {platform.python_version()}")
    (ROOT / "tests" / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nИтоги сохранены в {ROOT / 'tests' / 'results.md'}")
    return passed == len(results)


# Первый клиент запуска, нужен для замера времени объяснения
def cid_of(run_id, t):
    return client.get(f"/runs/{run_id}/clients", headers=auth(t), params={"page_size": 1}).json()["rows"][0]["ID клиента"]


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
