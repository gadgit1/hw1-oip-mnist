"""Мини-фаззер как у проверяющего: берёт сигнатуру из метаданных и шлёт запросы.

python scripts/fuzz.py http://localhost:8080 [число_запросов]
"""
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request


def call(url: str, body: bytes | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def main(base: str, total: int) -> None:
    for _ in range(60):
        try:
            if call(f"{base}/v2/health/ready")[0] == 200:
                break
        except OSError:
            time.sleep(1)
    model = f"{base}/v2/models/mnist"
    status, meta = call(model)
    assert status == 200, meta
    spec = meta["inputs"][0]
    shape = [1 if d == -1 else d for d in spec["shape"]]
    valid = {"name": spec["name"], "datatype": spec["datatype"], "shape": shape,
             "data": [random.random() for _ in range(math.prod(shape))]}
    status, result = call(f"{model}/infer", json.dumps({"inputs": [valid]}).encode())
    assert status == 200 and len(result["outputs"][0]["data"]) == 10, (status, result)

    junk = [None, True, -1, 0, 1.5, "", "INT8", [], {}, [[]], 10**20, 1e308, "\ud800"]
    for i in range(total):
        payload = {"id": str(i), "inputs": [dict(valid)]}
        target = random.choice([payload, payload["inputs"][0]])
        target[random.choice(list(target))] = random.choice(junk)
        body = json.dumps(payload).encode()
        if i % 10 == 0:
            body = body[: random.randrange(len(body))]
        status, _ = call(f"{model}/infer", body)
        assert status < 500, (status, body[:300])
    assert call(f"{base}/v2/health/live")[0] == 200
    print(f"OK: {total} fuzz requests, no 5xx")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), int(sys.argv[2]) if len(sys.argv) > 2 else 500)
