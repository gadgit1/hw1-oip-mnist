"""REST-сервер по Open Inference Protocol (v2)."""
import os
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.features import get_bias
from app.model import Model
from app.protocol import ApiError, parse_json, parse_request

SERVER_NAME = "oip-mnist-server"
SERVER_VERSION = os.getenv("APP_VERSION", "dev").removeprefix("v")
MODEL_NAME = os.getenv("MODEL_NAME", "mnist")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.onnx")
MAX_BATCH = int(os.getenv("MAX_BATCH", "256"))
MAX_BODY = int(os.getenv("MAX_BODY_BYTES", str(16 * 1024 * 1024)))

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = Model(MODEL_PATH)
    yield


app = FastAPI(title=SERVER_NAME, version=SERVER_VERSION, lifespan=lifespan)


def error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(ApiError)
async def on_api_error(_: Request, exc: ApiError):
    return error(str(exc), exc.status)


@app.exception_handler(HTTPException)
async def on_http_error(_: Request, exc: HTTPException):
    return error(str(exc.detail), exc.status_code)


@app.exception_handler(Exception)
async def on_unexpected(_: Request, exc: Exception):
    return error("internal server error", 500)


def check_model(name: str, version: str | None) -> None:
    if name != MODEL_NAME:
        raise ApiError("model not found", 404)
    if version is not None and version != MODEL_VERSION:
        raise ApiError("model version not found", 404)


@app.get("/v2")
@app.get("/v2/", include_in_schema=False)
async def server_metadata():
    return {"name": SERVER_NAME, "version": SERVER_VERSION, "extensions": []}


@app.get("/v2/health/live")
async def live():
    return {"live": True}


@app.get("/v2/health/ready")
async def ready():
    # в спецификации REST поле называется live, в gRPC ready: отдаём оба
    return {"live": True, "ready": True}


@app.get("/v2/models/{model_name}")
@app.get("/v2/models/{model_name}/versions/{model_version}")
async def model_metadata(request: Request, model_name: str, model_version: str | None = None):
    check_model(model_name, model_version)
    model: Model = request.app.state.model
    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": "onnx_onnxv1",
        "inputs": [{"name": model.input_name, "datatype": "FP32",
                    "shape": [-1, *model.sample_shape]}],
        "outputs": [{"name": model.output_name, "datatype": "FP32",
                     "shape": [-1, model.classes]}],
    }


@app.get("/v2/models/{model_name}/ready")
@app.get("/v2/models/{model_name}/versions/{model_version}/ready")
async def model_ready(model_name: str, model_version: str | None = None):
    check_model(model_name, model_version)
    return {"name": MODEL_NAME, "ready": True}


async def read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            raise ApiError("request body is too large", 413)
    return bytes(body)


def run_inference(model: Model, body: bytes) -> dict:
    payload = parse_json(body)
    request_id, batch = parse_request(
        payload, model.input_name, model.output_name, model.sample_shape, MAX_BATCH)
    parameters = payload.get("parameters") or {}
    bias = None
    if "entity_id" in parameters:
        bias = get_bias(parameters["entity_id"], model.classes)
    with np.errstate(all="ignore"):
        result = model.predict(batch)
    if bias is not None:
        result = result + np.array(bias, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ApiError("input values are too large: model output overflowed")
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "id": request_id if request_id is not None else str(uuid.uuid4()),
        "outputs": [{"name": model.output_name, "datatype": "FP32",
                     "shape": list(result.shape), "data": result.ravel().tolist()}],
    }


INFER_SCHEMA = {"requestBody": {"required": True, "content": {"application/json": {"schema": {
    "type": "object",
    "required": ["inputs"],
    "properties": {
        "id": {"type": "string"},
        "parameters": {"type": "object"},
        "inputs": {"type": "array", "minItems": 1, "maxItems": 1, "items": {
            "type": "object",
            "required": ["name", "shape", "datatype", "data"],
            "properties": {
                "name": {"type": "string"},
                "shape": {"type": "array", "items": {"type": "integer"}},
                "datatype": {"type": "string", "enum": ["FP32"]},
                "data": {"type": "array", "items": {}},
            }}},
        "outputs": {"type": "array", "items": {"type": "object"}},
    }}}}}}


@app.post("/v2/models/{model_name}/infer", openapi_extra=INFER_SCHEMA)
@app.post("/v2/models/{model_name}/versions/{model_version}/infer", openapi_extra=INFER_SCHEMA)
async def infer(request: Request, model_name: str, model_version: str | None = None):
    check_model(model_name, model_version)
    body = await read_body(request)
    # разбор и инференс нагружают CPU: уносим из event loop, чтобы health отвечал
    result = await run_in_threadpool(run_inference, request.app.state.model, body)
    return JSONResponse(result)
