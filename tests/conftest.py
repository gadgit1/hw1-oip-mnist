import os

import pytest
from fastapi.testclient import TestClient

from tests.make_stub_model import build


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("m") / "model.onnx")
    build(path)
    os.environ["MODEL_PATH"] = path
    from app.main import app

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
