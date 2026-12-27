import json
import random

import pytest

URL = "/v2/models/mnist/infer"


def request(n=1, **tensor):
    base = {"name": "Input3", "datatype": "FP32", "shape": [n, 1, 28, 28], "data": [0.5] * 784 * n}
    return {"id": "42", "inputs": [base | tensor]}


@pytest.mark.parametrize("path", [
    "/v2", "/v2/", "/v2/health/live", "/v2/health/ready", "/v2/models/mnist",
    "/v2/models/mnist/ready", "/v2/models/mnist/versions/v1",
    "/v2/models/mnist/versions/v1/ready"])
def test_get(client, path):
    assert client.get(path).status_code == 200


@pytest.mark.parametrize("n", [1, 3])
def test_infer(client, n):
    r = client.post(URL, json=request(n))
    assert r.status_code == 200
    out = r.json()["outputs"][0]
    assert r.json()["id"] == "42" and out["shape"] == [n, 10] and len(out["data"]) == 10 * n


def test_nested_data(client):
    nested = [[[[0.0] * 28 for _ in range(28)]]]
    assert client.post(URL, json=request(data=nested)).status_code == 200


@pytest.mark.parametrize("tensor", [
    {"name": "x"}, {"datatype": "INT64"}, {"shape": [0, 1, 28, 28]}, {"shape": [-1, 1, 28, 28]},
    {"shape": [10**30, 1, 28, 28]}, {"shape": [True, 1, 28, 28]}, {"shape": "1"}, {"data": None},
    {"data": [1]}, {"data": ["a"] * 784}, {"data": [True] * 784}, {"data": [1e39] * 784},
    {"data": [10**400] * 784}, {"data": [3e38] * 784}, {"data": [[1], 2]}])
def test_bad_tensor(client, tensor):
    r = client.post(URL, json=request(**tensor))
    assert r.status_code == 400 and r.json()["error"]


@pytest.mark.parametrize("body", [
    b"", b"{", b"[]", b"null", b"\xff\xfe\x00", b"[" * 100_000, b'{"inputs": NaN}',
    b'{"inputs": ' + b"9" * 5000 + b"}", b'{"id": 1}', b'{"outputs": 5, "inputs": []}'])
def test_bad_body(client, body):
    assert client.post(URL, content=body).status_code == 400


def test_too_large(client):
    assert client.post(URL, content=b" " * (17 * 1024 * 1024)).status_code == 413


def test_not_found(client):
    assert client.post("/v2/models/nope/infer", json=request()).status_code == 404
    assert client.get("/v2/models/mnist/versions/v9").status_code == 404
    assert "error" in client.get("/nope").json()


def test_random_mutations_never_500(client):
    rng = random.Random(1)
    junk = [None, True, -1, 0, 1.5, "", "FP32", [], {}, [[]], 10**20, "\ud800"]
    for _ in range(500):
        payload = request()
        target = rng.choice([payload, payload["inputs"][0]])
        target[rng.choice(list(target))] = rng.choice(junk)
        r = client.post(URL, content=json.dumps(payload).encode())
        assert r.status_code < 500, payload
