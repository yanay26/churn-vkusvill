# Рекомендации по клиенту. Действия выбирает система по данным клиента (сигналы), пояснение «что видно по данным»
# тоже собирает система из его цифр, а языковая модель пишет для каждого действия, что именно отправить.
# Если сигналов нет, это наблюдение без воздействия, и модель не вызывается.
# Если модель недоступна или ответила не по формату, действия и пояснение остаются, без текста от модели
from __future__ import annotations

import json
import os
import re
import time
import uuid

import pandas as pd
import requests

from churn.core.scoring import signal_masks

TOP_FACTORS = 5          # сколько самых сильных признаков передаём модели
HOW_MAX_LEN = 250        # длиннее пояснение к действию обрезаем
SHORT_HISTORY = 5        # меньше стольких заказов за всё время считаем историю короткой
CALENDAR_FEATURES = ("Месяц года", "Дней до праздника")   # время года, а не поведение клиента
# Признаки про интервал между заказами: у клиента с одним заказом интервала нет, и их значения ничего не значат
INTERVAL_FEATURES = ("Пауза в интервалах", "Обычный интервал", "Разброс интервалов")
OBSERVE = 8              # номер действия «наблюдение»


# Модель недоступна или ответила не так, как нужно
class RecommendError(Exception):
    pass


# Действия: номер, название для сотрудника, что это за механика (для модели).
# Все они рассылки или уведомления, личного контакта с клиентом нет
CATALOG = {
    1: ("Напомнить про подборку «6 скидок»",
        "ежедневная подборка товаров со скидкой в приложении, зависит от выбранного магазина или даркстора"),
    2: ("Напомнить про «Любимый продукт»",
        "скидка на один выбранный клиентом товар на неделю"),
    3: ("Напомнить о привычных товарах",
        "уведомление или рассылка с товарами, которые клиент покупал раньше"),
    4: ("Сообщить, что привычные товары сейчас со скидкой по карте лояльности",
        "уведомление о выгодной цене на товары, которые клиент берёт чаще всего"),
    5: ("Предложить тематическую подборку",
        "подборка в приложении, например для ужина или здорового питания"),
    6: ("Дать приветственный промокод на повторный заказ",
        "промокод для клиента, который сделал один-два заказа"),
    7: ("Отправить короткий опрос и бонус за обратную связь",
        "опрос о причинах паузы в заказах, за ответ начисляются бонусы"),
    8: ("Наблюдение, без воздействия", "повода для рассылки нет"),
}

# Группы похожих действий: из одной группы в рекомендацию берём только одно
GROUPS = {1: "вернуть", 2: "вернуть", 3: "вернуть", 4: "корзина", 5: "корзина", 6: "новый", 7: "опрос"}

# Действие по правилам для каждого основного признака риска (колонка «Что сделать» в таблице)
REASON_ACTION = {
    "новый клиент": 6, "давно не покупал": 3, "снизил частоту": 1,
    "снизил средний чек": 4, "снизил сумму": 5, "редко покупает": OBSERVE, "другое": OBSERVE,
}


def rule_action(reason: str) -> str:
    # Название действия по основному признаку риска
    return CATALOG[REASON_ACTION.get(reason, OBSERVE)][0]


# Сигналы и выбор действий

def signals(row, cfg: dict) -> dict:
    # Сигналы по строке клиента: те же правила, что дают основной признак риска, плюс надёжность истории
    cols = ["mean_gap_days", "recency_ratio", "orders_change", "check_change", "n_orders_recent", "avg_check_recent",
            "n_orders_prev", "avg_check_prev", "tenure_days", "n_orders_total"]
    df = pd.DataFrame([[float(row[c]) for c in cols]], columns=cols)
    out = {k: bool(v.iloc[0]) for k, v in signal_masks(df, cfg).items()}
    out["short_history"] = float(df["n_orders_total"].iloc[0]) < SHORT_HISTORY
    return out


def candidates(sig: dict) -> list[int]:
    # Номера подходящих действий в порядке важности. Пустой список означает наблюдение.
    # «Любимый продукт» берём только у клиентов с длинной историей: короткая не говорит о привычных товарах
    found = []
    if sig["new"]:
        found += [6]
    if sig["overdue"]:
        found += [3, 7, 1]
    elif sig["due"]:
        found += [3]
    if sig["freq"]:
        found += [1, 3] + ([] if sig["short_history"] or sig["new"] else [2])
    if sig["check"]:
        found += [4, 5]
    if sig["sum"] and not (sig["freq"] or sig["check"]):
        found += [1, 5]
    return list(dict.fromkeys(found))


def choose_actions(allowed: list[int], reason: str, max_actions: int) -> list[int]:
    # Первое действие по основному признаку риска, дальше самые важные из других групп: два похожих напоминания не берём
    first = REASON_ACTION.get(reason)
    order = ([first] if first in allowed else []) + [n for n in allowed if n != first]
    chosen, used = [], set()
    for n in order:
        if GROUPS[n] not in used and len(chosen) < max_actions:
            chosen.append(n)
            used.add(GROUPS[n])
    return chosen


def explain_text(sig: dict, row, cfg: dict) -> str:
    # Что видно по данным клиента: собираем из его цифр, без обращения к модели, чтобы не было выдуманных причин
    w = cfg["active_window_days"]
    parts = []
    if row["mean_gap_days"] > 0:
        parts.append(f"С последнего заказа прошло {row['days_since_last']:.0f} дн. при обычном интервале "
                     f"{row['mean_gap_days']:.0f} дн.")
    else:
        parts.append(f"Заказ всего один, он был {row['days_since_last']:.0f} дн. назад, обычного интервала ещё нет.")
    if sig["freq"]:
        parts.append(f"Заказов за последние {w} дней {row['n_orders_recent']:.0f}, за предыдущие {row['n_orders_prev']:.0f}.")
    if sig["check"]:
        parts.append(f"Средний чек за последние 90 дней {row['avg_check_recent']:.0f} ₽, а в предыдущие 90 дней {row['avg_check_prev']:.0f} ₽.")
    if sig["short_history"]:
        parts.append(f"История короткая ({row['n_orders_total']:.0f} заказов), поэтому выводы о привычках неточны.")
    return " ".join(parts)


def observe_comment(sig: dict, row, cfg: dict) -> str:
    # Пояснение к наблюдению
    text = explain_text(sig, row, cfg)
    return "Поведение не ухудшилось. " + text + ("" if sig["short_history"] else " Частота и чек без заметного снижения.")


# Что отправляем модели

def factors_from_explain(data: dict, top: int = TOP_FACTORS, has_interval: bool = True) -> list[dict]:
    # Самые сильные признаки клиента из объяснения риска. Календарные признаки пропускаем:
    # они говорят о времени года, а не о клиенте. ID клиента сюда не попадает
    result = []
    for item in data["items"]:
        name, _, value = item["name"].rpartition(": ")
        name = name or item["name"]
        if name.startswith(CALENDAR_FEATURES) or (not has_interval and name.startswith(INTERVAL_FEATURES)):
            continue
        result.append({"name": name, "value": value or "—", "effect": round(item["delta"] * 100, 1)})
    return result[:top]


def facts_from_row(row, cfg: dict) -> list[str]:
    # Понятные факты о клиенте из строки расчёта: тип, давность, частота, чек, сумма. Без ID
    w = cfg["active_window_days"]
    lines = [f"Тип клиента: {row['client_type']}",
             f"Дней с последнего заказа: {row['days_since_last']:.0f}"]
    if row["mean_gap_days"] > 0:
        lines.append(f"Обычный интервал между заказами: {row['mean_gap_days']:.0f} дн. "
                     f"(без заказа уже {row['recency_ratio']:.1f} обычных интервалов)")
    else:
        lines.append("Заказ всего один, обычного интервала между заказами нет")
    lines.append(f"Заказов за последние {w} дней: {row['n_orders_recent']:.0f}, за предыдущие {w} дней: {row['n_orders_prev']:.0f}")
    check = f"Средний чек за {w} дней: {row['avg_check_recent']:.0f} ₽"
    if row["avg_check_prev"] > 0:
        check += f" (раньше {row['avg_check_prev']:.0f} ₽)"
    lines.append(check)
    lines.append(f"Сумма покупок за {w} дней: {row['sum_recent']:.0f} ₽")
    lines.append(f"Клиент с нами {row['tenure_days']:.0f} дн., заказов за всё время: {row['n_orders_total']:.0f}")
    # Как клиент заказывает: канал и экспресс за недавнее окно. Колонок может не быть в старых расчётах
    if "share_delivery_recent" in row.index:
        deliv = float(row["share_delivery_recent"])
        lines.append(f"Канал за последние {w} дней: доставка {deliv:.0%}, магазин {1 - deliv:.0%}")
    if "share_express_recent" in row.index and float(row["share_express_recent"]) > 0:
        lines.append(f"Экспресс-доставка: {float(row['share_express_recent']):.0%} заказов за последние {w} дней")
    return lines


def build_messages(data: dict, cfg: dict, facts: list[str], chosen: list[int], explanation: str,
                   has_interval: bool = True) -> list[dict]:
    # Сообщения для модели. Данные обезличены: только группа риска, вероятность, факты и признаки без ID клиента.
    # Действия уже выбраны системой, модель пишет к каждому из них, что отправить
    ct = cfg["client_types"]
    system = (
        "Ты CRM-аналитик ВкусВилл (магазины и доставка). Система нашла клиента с риском оттока и выбрала для него действия "
        "по удержанию. Твоя задача: для каждого выбранного действия написать сотруднику, что именно отправить этому клиенту.\n\n"
        f"Контекст. Отток: клиент не сделает ни одного заказа в течение своего срока. Срок это {cfg['horizon_gap_factor']:g} обычных "
        f"интервала между его заказами, но не меньше {cfg['horizon_days']} и не больше {cfg['horizon_max_days']} дней. "
        "Все действия это рассылки и уведомления в приложении, личного контакта с клиентом нет. "
        f"Типы клиентов: новый (первый заказ не раньше {ct['new_max_tenure_days']} дней назад), "
        f"ценный (верхние {ct['valuable_top_share'] * 100:.0f}% активных по сумме покупок), обычный (остальные). "
        "«Обычный интервал» это среднее число дней между заказами клиента.\n\n"
        "Правила:\n"
        "1. Не меняй выбранные действия и их порядок. Для каждого напиши одну фразу до 25 слов: что отправить и на чём сделать акцент.\n"
        "2. Опирайся только на данные карточки. Не придумывай причины ухода, товары, категории и интересы клиента. "
        "Не пиши, что клиент потерял интерес или недоволен: причины неизвестны.\n"
        "3. Не называй размеры скидок и бонусов и сроки акций, их задаёт маркетинг. "
        "Рассылка уходит сразу, поэтому не пиши, через сколько дней её отправить.\n"
        "4. Цифры бери из карточки как есть, отношения и проценты сам не считай.\n"
        "5. Пиши по-русски, для сотрудника, без тире и без слов «важно», «необходимо», «повысить лояльность». "
        "Не упоминай ID клиента и слово SHAP.\n"
        "Отвечай строго одним JSON без пояснений и без markdown."
    )
    lines = [f"Группа риска: {data['risk_group']}", f"Вероятность оттока: {data['total'] * 100:.1f}%"]
    lines.append("")
    lines.append("Факты о клиенте:")
    lines += [f"- {line}" for line in facts]
    lines.append("")
    lines.append(f"Что видно по данным (это увидит сотрудник в пояснении): {explanation}")
    lines.append("")
    lines.append("Что сильнее всего повлияло на оценку риска (эффект в процентных пунктах, плюс повышает риск):")
    for f in factors_from_explain(data, has_interval=has_interval):
        lines.append(f"- {f['name']}: значение {f['value']}, эффект {f['effect']:+.1f}")
    lines.append("")
    lines.append("Выбранные действия:")
    for i, n in enumerate(chosen, 1):
        lines.append(f"{i}. {CATALOG[n][0]}: {CATALOG[n][1]}")
    lines.append("")
    example = ", ".join(['"Показать в уведомлении товары, которые клиент берёт почти в каждом заказе"',
                         '"Добавить на главный экран приложения подборку с акцентом на ужин"'][:len(chosen)])
    lines.append(f'Формат ответа: {{"how": [по одной фразе на каждое действие, в том же порядке, всего {len(chosen)}]}}')
    lines.append(f'Пример формата, текст в нём условный, в ответ его не переноси: {{"how": [{example}]}}')
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]


# Разбор ответа

def parse_answer(text: str, count: int) -> list[str]:
    # Достаёт JSON из ответа: список фраз по одной на каждое выбранное действие
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise RecommendError("Модель ответила не в нужном формате")
    try:
        answer = json.loads(match.group(0))
    except ValueError:
        raise RecommendError("Модель ответила не в нужном формате")
    how = answer.get("how") if isinstance(answer, dict) else None
    if not isinstance(how, list) or not how:
        raise RecommendError("Модель не написала тексты к действиям")
    how = [str(h).strip()[:HOW_MAX_LEN] for h in how[:count]]
    return how + [""] * (count - len(how))


# GigaChat

# Клиент GigaChat API. Ключ авторизации берём из переменной окружения GIGACHAT_AUTH_KEY (файл .env)
class GigaChat:

    def __init__(self, conf: dict):
        self.auth_url = conf["auth_url"]
        self.api_url = conf["api_url"].rstrip("/")
        self.scope = conf["scope"]
        self.model = conf["model"]
        self.timeout = conf.get("timeout", 30)
        # Путь к файлу с сертификатами НУЦ Минцифры, если системные не подходят
        self.verify = os.environ.get("GIGACHAT_CA_BUNDLE") or conf.get("ca_bundle") or True
        self._token = None
        self._expires = 0.0

    def _access_token(self) -> str:
        # Токен живёт около получаса: берём новый только когда старый заканчивается
        if self._token and time.time() < self._expires - 60:
            return self._token
        key = os.environ.get("GIGACHAT_AUTH_KEY")
        if not key:
            raise RecommendError("Не задан ключ GIGACHAT_AUTH_KEY в файле .env")
        try:
            resp = requests.post(
                self.auth_url, data={"scope": self.scope}, timeout=self.timeout, verify=self.verify,
                headers={"Authorization": f"Basic {key}", "RqUID": str(uuid.uuid4()),
                         "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
        except requests.exceptions.SSLError:
            raise RecommendError("Ошибка сертификата: установите сертификаты НУЦ Минцифры или укажите GIGACHAT_CA_BUNDLE")
        except requests.exceptions.RequestException:
            raise RecommendError("Не удалось связаться с GigaChat")
        if resp.status_code != 200:
            raise RecommendError(f"GigaChat не выдал токен (код {resp.status_code}): проверьте ключ")
        body = resp.json()
        self._token = body["access_token"]
        self._expires = body["expires_at"] / 1000   # в ответе время в миллисекундах
        return self._token

    def complete(self, messages: list[dict]) -> str:
        # Один запрос к модели, возвращает текст ответа
        token = self._access_token()
        try:
            resp = requests.post(
                f"{self.api_url}/chat/completions", timeout=self.timeout, verify=self.verify,
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json={"model": self.model, "messages": messages, "temperature": 0.3, "max_tokens": 900})
        except requests.exceptions.RequestException:
            raise RecommendError("Не удалось связаться с GigaChat")
        if resp.status_code != 200:
            raise RecommendError(f"GigaChat вернул ошибку (код {resp.status_code})")
        try:
            return resp.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError):
            raise RecommendError("GigaChat прислал ответ неожиданного вида")


_provider = None


def get_provider(cfg: dict):
    # Провайдер создаём один раз, чтобы не запрашивать токен на каждый запрос
    global _provider
    conf = cfg["recommendations"]
    if conf["provider"] == "gigachat" and _provider is None:
        _provider = GigaChat(conf["gigachat"])
    return _provider


# Главная функция

def recommend(data: dict, cfg: dict, provider=None, row=None) -> dict:
    # Рекомендация для клиента. Всегда возвращает результат: при любой неудаче с моделью остаются
    # выбранные действия и пояснение по данным, без текста от модели.
    # row: строка клиента из таблицы расчёта, по ней считаются сигналы
    base = {"source": "rules", "actions": [], "details": [], "comment": "", "notice": "", "observe": False}
    if data["risk_group"] == "низкий":
        return base
    sig = signals(row, cfg)
    allowed = candidates(sig)
    if not allowed:
        # Повода для воздействия нет: решение принимает система, модель не нужна
        return {**base, "actions": [CATALOG[OBSERVE][0]], "comment": observe_comment(sig, row, cfg), "observe": True}
    chosen = choose_actions(allowed, data["reason"], cfg["recommendations"]["max_actions"])
    explanation = explain_text(sig, row, cfg)
    rules = {**base, "actions": [CATALOG[n][0] for n in chosen], "details": [""] * len(chosen), "comment": explanation}
    provider = provider or get_provider(cfg)
    if provider is None:
        return rules
    try:
        messages = build_messages(data, cfg, facts_from_row(row, cfg), chosen, explanation,
                                  has_interval=row["mean_gap_days"] > 0)
        how = parse_answer(provider.complete(messages), len(chosen))
        return {**rules, "source": "llm", "details": how}
    except RecommendError as e:
        return {**rules, "notice": str(e)}