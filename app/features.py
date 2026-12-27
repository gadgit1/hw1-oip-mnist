"""База признаков в Redis. Мини-клиент на сокетах: redis-py нет в списке разрешённых пакетов."""
import math
import os
import re
import socket

from app.protocol import ApiError

ENTITY_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _command(*args: str) -> bytes:
    parts = [a.encode() for a in args]
    head = b"*%d\r\n" % len(parts)
    return head + b"".join(b"$%d\r\n%s\r\n" % (len(p), p) for p in parts)


def _reply(stream) -> bytes | None:
    """Разбирает только нужные ответы: статус, ошибку и строку."""
    line = stream.readline()
    if not line.endswith(b"\r\n"):
        raise OSError("connection closed")
    kind, rest = line[:1], line[1:-2]
    if kind == b"+":
        return rest
    if kind == b"$":
        size = int(rest)
        if size < 0:
            return None
        data = stream.read(size + 2)
        if len(data) != size + 2:
            raise OSError("connection closed")
        return data[:-2]
    raise OSError("database error")


def get_bias(entity_id: object, classes: int) -> list[float]:
    """Поправки к логитам для объекта: строка из classes чисел через запятую."""
    if not isinstance(entity_id, str) or not ENTITY_ID.fullmatch(entity_id):
        raise ApiError("entity_id must match [A-Za-z0-9_-]{1,64}")
    host = os.getenv("FEATURES_HOST")
    user, password = os.getenv("DB_USER"), os.getenv("DB_PASSWORD")
    if not (host and user and password):
        raise ApiError("feature store is not configured")
    try:
        address = (host, int(os.getenv("FEATURES_PORT", "6379")))
        with socket.create_connection(address, timeout=2) as sock, sock.makefile("rb") as stream:
            sock.sendall(_command("AUTH", user, password))
            _reply(stream)
            sock.sendall(_command("GET", f"features:{entity_id}"))
            raw = _reply(stream)
    except (OSError, ValueError):
        raise ApiError("feature store is unavailable", 503) from None
    if raw is None:
        raise ApiError("unknown entity_id", 404)
    try:
        bias = [float(v) for v in raw.split(b",")]
    except ValueError:
        bias = []
    if len(bias) != classes or not all(math.isfinite(v) and abs(v) <= 1e6 for v in bias):
        raise ApiError("stored features are invalid", 503)
    return bias
