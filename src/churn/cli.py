# Команды проекта (запуск: python -m churn.cli КОМАНДА)
# Данные: synth, check, features, train, score
# Пользователи: create-user, list-users, check-login
# Модели в базе: list-models
from __future__ import annotations

import argparse
import getpass
from pathlib import Path

import pandas as pd

from churn.config import load_config, resolve_path
from churn.core.results import display_table, summarize, to_csv_bytes
from churn.core.scoring import load_bundle, score_orders
from churn.core.train import train_and_compare
from churn.db import crud
from churn.db.session import session_scope
from churn.domain.features import build_features
from churn.domain.labels import make_labels
from churn.domain.schema import SchemaError, read_table, validate_orders
from churn.domain.synthetic import generate_orders


# Команды для работы с пользователями
def _user_commands(args) -> None:
    with session_scope() as session:
        if args.cmd == "create-user":
            # Пароль вводится скрытно, чтобы не оставаться в истории терминала
            password = getpass.getpass("Пароль (не короче 8 символов): ")
            if password != getpass.getpass("Повторите пароль: "):
                print("Пароли не совпали. Пользователь не создан.")
                return
            try:
                user = crud.create_user(session, args.username, password, args.role)
            except ValueError as e:
                print(f"Не получилось: {e}")
                return
            print(f"Создан пользователь «{user.username}», роль: {user.role}")

        elif args.cmd == "list-users":
            users = crud.list_users(session)
            if not users:
                print("Пользователей пока нет. Создайте: python -m churn.cli create-user --username ИМЯ --role admin")
            for u in users:
                print(f"{u.id}: {u.username}, роль {u.role}, {'активен' if u.is_active else 'отключён'}")

        elif args.cmd == "list-models":
            for m in crud.list_models(session):
                mark = " (действующая)" if m.is_active else ""
                pr = f"{m.pr_auc:.3f}" if m.pr_auc is not None else "нет"
                print(f"{m.id}: {m.algorithm}, обучена {m.trained_at:%d.%m.%Y %H:%M}, PR-AUC {pr}{mark}")

        elif args.cmd == "check-login":
            password = getpass.getpass("Пароль: ")
            ok = crud.authenticate(session, args.username, password)
            print("Пароль верный" if ok else "Неверный логин или пароль")


def main(argv=None) -> None:
    # Описание команд и их параметров
    parser = argparse.ArgumentParser(prog="churn")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="создать синтетические заказы")
    s.add_argument("--out", default="data/synthetic_orders.csv")
    s.add_argument("--clients", type=int, default=None, help="сколько клиентов; по умолчанию из config/default.yaml")

    c = sub.add_parser("check", help="проверить файл заказов")
    c.add_argument("--data", required=True)

    f = sub.add_parser("features", help="показать признаки и метку оттока на дату среза")
    f.add_argument("--data", required=True)
    f.add_argument("--cutoff", default=None, help="дата среза ГГГГ-ММ-ДД")

    t = sub.add_parser("train", help="обучить и сравнить модели")
    t.add_argument("--data", required=True)

    sc = sub.add_parser("score", help="посчитать риск оттока по файлу заказов")
    sc.add_argument("--data", required=True)
    sc.add_argument("--cutoff", default=None, help="дата среза; по умолчанию день после последнего заказа")
    sc.add_argument("--out", default="runs/manual_scored.csv")

    u = sub.add_parser("create-user", help="создать пользователя")
    u.add_argument("--username", required=True)
    u.add_argument("--role", default="analyst", choices=crud.ROLES)

    sub.add_parser("list-users", help="показать пользователей")

    sub.add_parser("list-models", help="показать обученные модели из базы")

    lg = sub.add_parser("check-login", help="проверить логин и пароль")
    lg.add_argument("--username", required=True)

    args = parser.parse_args(argv)
    cfg = load_config()

    # Команды с пользователями выполняем сразу, остальным нужны данные
    if args.cmd in ("create-user", "list-users", "check-login", "list-models"):
        _user_commands(args)
        return

    if args.cmd == "synth":
        df = generate_orders(n_clients=args.clients or cfg["synthetic"]["clients"], seed=cfg["seed"], synth=cfg["synthetic"])
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"Заказов: {len(df)}, клиентов: {df['client_id'].nunique()} -> {args.out}")
        return

    # Остальные команды начинаются с чтения и проверки файла заказов
    try:
        orders, report = validate_orders(read_table(args.data), cfg)
    except SchemaError as e:
        print(f"Файл не подходит: {e}")
        return

    if args.cmd == "check":
        print("Файл прошёл проверку. Отчёт:")
        for key, value in report.items():
            print(f"  {key}: {value}")

    elif args.cmd == "features":
        # Если дата не указана, берём такую, чтобы после неё остался полный горизонт для метки
        if args.cutoff:
            cutoff = pd.Timestamp(args.cutoff)
        else:
            cutoff = orders["order_dt"].max().normalize() - pd.Timedelta(days=cfg["horizon_max_days"])
        feats = build_features(orders, cutoff, cfg)
        feats["churn"] = make_labels(orders, cutoff, cfg, feats.index, feats["mean_gap_days"]).to_numpy()
        print(f"Дата среза: {cutoff.date()}")
        print(f"Активных клиентов: {len(feats)}, доля оттока: {feats['churn'].mean():.1%}")
        pd.set_option("display.width", 200)
        print(feats.head(3).round(2).T)

    elif args.cmd == "train":
        out_dir = resolve_path(cfg, "models")
        res = train_and_compare(orders, cfg, out_dir=out_dir)
        pd.set_option("display.width", 200)
        print(res["table"].round(3).set_index("model").T)
        print(f"\nЛучшая модель: {res['best']}. Сохранена в {out_dir}")
        # Запись об обученной модели попадает в таблицу models и становится действующей
        with session_scope() as session:
            model = crud.register_model(session, res["bundle"])
            print(f"В базе: модель №{model.id}, PR-AUC {model.pr_auc:.3f}, ROC-AUC {model.roc_auc:.3f}")

    elif args.cmd == "score":
        # Ручной расчёт без сервера. Результат пишется в файл --out
        bundle = load_bundle(resolve_path(cfg, "models") / "model.joblib")
        scored = score_orders(orders, bundle, cfg, cutoff=args.cutoff)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_bytes(to_csv_bytes(display_table(scored, cfg)))
        print(f"Модель: {bundle['name']}")
        print(summarize(scored))
        print(f"Полный список -> {args.out}")


if __name__ == "__main__":
    main()