---
name: churn-project-conventions
description: Структура проекта churn-vkusvill (прогноз оттока клиентов e-grocery), слои кода, настройки в config/default.yaml, роли, рекомендации, команды запуска и проверки. Используй при любой правке кода в этом репозитории.
---

# Проект churn-vkusvill

Система принимает выгрузку заказов, считает вероятность оттока для активных клиентов, делит их на группы риска, показывает основную причину риска и рекомендуемое действие, выгружает список в CSV.

## Структура

```
config/default.yaml        все бизнес-параметры (пороги, окна, параметры синтетики)
src/churn/
  config.py                чтение конфига и путей
  cli.py                   команды: synth, check, features, train, score, create-user, list-users, list-models, check-login
  domain/                  специфика данных: schema, labels, features, synthetic
  core/                    общая логика: train, scoring, results, recommend, service
  api/                     FastAPI: main (маршруты), deps (токены и права)
  db/                      SQLAlchemy (SQLite): models, session, crud, security
web/                       интерфейс на HTML, CSS и JavaScript (app.js, charts.js)
tests/                     system_check.py (39 проверок), check_recommend.py
data/  models/  runs/      данные, обученные модели, результаты запусков (в Git не попадают)
```

## Правила

- Числа и пороги не вшиваются в код: всё, что зависит от бизнеса, лежит в `config/default.yaml`.
- Названия колонок входного файла задаются в разделе `columns` конфига. Обязательные колонки: `client_id`, `order_dt`, `amount`, `channel`, `is_express`, `status`. Необязательные: `district`, `has_refund`.
- Логика расчёта живёт в `domain` и `core`, API только вызывает её и проверяет права.
- Подписи признаков и причин на русском задаются в `core/results.py` и `core/recommend.py`. Если подпись меняется, старые сохранённые расчёты хранят прежнюю (подписи записываются в `result.json`).

## Роли и доступ

- `analyst` загружает файл, видит свои запуски и публикует их.
- `manager` видит только опубликованные запуски и может выгружать список.
- `admin` видит все запуски и управляет пользователями.

## Рекомендации

Действие выбирает код по основной причине риска (`REASON_ACTION` в `core/recommend.py`). GigaChat только формулирует, как выполнить действие, и получает обезличенные данные: без ID клиента. Если модель недоступна или нет ключа, система показывает действия без пояснений.

## Команды

```
python -m churn.cli synth
python -m churn.cli train --data data/synthetic_orders.csv
python tests/system_check.py
python -m churn.cli create-user --username ИМЯ --role analyst
uvicorn churn.api.main:app --reload
```

После смены данных или модели нужно сбросить старые расчёты (`rm -f data/churn.db; rm -rf runs/run_*`) и заново создать пользователей, иначе интерфейс покажет прежний расчёт.
