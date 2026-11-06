# Хеширование и проверка паролей
import hashlib
import hmac
import os

ITERATIONS = 200_000  

# Превращает пароль в строку для базы. Сам пароль нигде не хранится.
# Формат строки: алгоритм$число повторов$соль$хеш
def hash_password(password: str) -> str:
    salt = os.urandom(16)  # случайная соль: у одинаковых паролей получаются разные хеши
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"


# Проверяет пароль: хеширует введённый пароль с той же солью и сравнивает с сохранённым хешем
def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
    except (ValueError, TypeError):
        return False  # строка в базе повреждена или в неверном формате
    return hmac.compare_digest(digest.hex(), digest_hex)