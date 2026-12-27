import socket
import threading

import pytest

URL = "/v2/models/mnist/infer"


def request(entity_id):
    tensor = {"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28], "data": [0.5] * 784}
    return {"parameters": {"entity_id": entity_id}, "inputs": [tensor]}


@pytest.fixture
def store(monkeypatch):
    """Заглушка Redis: на AUTH отвечает OK, на GET возвращает заданное значение."""
    value = {"reply": b"$-1\r\n"}
    server = socket.create_server(("127.0.0.1", 0))

    def serve():
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                conn.recv(1024)
                conn.sendall(b"+OK\r\n")
                conn.recv(1024)
                conn.sendall(value["reply"])

    threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setenv("FEATURES_HOST", "127.0.0.1")
    monkeypatch.setenv("FEATURES_PORT", str(server.getsockname()[1]))
    monkeypatch.setenv("DB_USER", "u")
    monkeypatch.setenv("DB_PASSWORD", "p")
    yield value
    server.close()


def bulk(text):
    return f"${len(text)}\r\n{text}\r\n".encode()


def test_features_change_answer(client, store):
    store["reply"] = bulk("0,0,0,100,0,0,0,0,0,0")
    data = client.post(URL, json=request("user-1")).json()["outputs"][0]["data"]
    assert data.index(max(data)) == 3


@pytest.mark.parametrize("reply,status", [
    (b"$-1\r\n", 404), (b"-ERR no\r\n", 503), (bulk("1,2"), 503), (bulk("a"), 503)])
def test_store_errors(client, store, reply, status):
    store["reply"] = reply
    assert client.post(URL, json=request("user-1")).status_code == status


@pytest.mark.parametrize("entity_id", [1, "", "a b", "x" * 65, None])
def test_bad_entity(client, store, entity_id):
    assert client.post(URL, json=request(entity_id)).status_code == 400


def test_not_configured(client, monkeypatch):
    monkeypatch.delenv("FEATURES_HOST", raising=False)
    assert client.post(URL, json=request("user-1")).status_code == 400
