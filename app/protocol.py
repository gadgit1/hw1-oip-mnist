"""Разбор и строгая проверка InferenceRequest. Любой плохой вход даёт ApiError, а не 500."""
import json
import math

import numpy as np

FP32_MAX = float(np.finfo(np.float32).max)


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _reject_constant(value: str):
    raise ValueError(f"{value} is not allowed")


def parse_json(body: bytes) -> dict:
    try:
        payload = json.loads(body, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ApiError(f"invalid JSON: {exc}"[:300]) from None
    if not isinstance(payload, dict):
        raise ApiError("request body must be a JSON object")
    return payload


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _to_float(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError("data must contain only numbers")
    if not -FP32_MAX <= value <= FP32_MAX or (isinstance(value, float) and math.isnan(value)):
        raise ApiError("data value is out of FP32 range")
    return float(value)


def _flatten(data, shape: list[int]) -> list[float]:
    """Принимает плоский список или вложенный, точно повторяющий shape."""
    size = math.prod(shape)
    if not isinstance(data, list):
        raise ApiError("data must be an array")
    if not data or not isinstance(data[0], list):
        if len(data) != size:
            raise ApiError(f"data has {len(data)} elements, shape requires {size}")
        return [_to_float(v) for v in data]
    level = [data]
    for dim in shape:
        if any(not isinstance(item, list) or len(item) != dim for item in level):
            raise ApiError("nested data does not match shape")
        level = [child for item in level for child in item]
    return [_to_float(v) for v in level]


def parse_request(payload: dict, input_name: str, output_name: str,
                  sample_shape: tuple[int, ...], max_batch: int):
    request_id = payload.get("id")
    if request_id is not None and not isinstance(request_id, str):
        raise ApiError("id must be a string")
    if request_id is not None:
        try:
            request_id.encode()  # одиночные суррогаты нельзя вернуть в ответе
        except UnicodeEncodeError:
            raise ApiError("id must be a valid UTF-8 string") from None
    if payload.get("parameters") is not None and not isinstance(payload["parameters"], dict):
        raise ApiError("parameters must be an object")

    outputs = payload.get("outputs")
    if outputs is not None:
        if not isinstance(outputs, list) or any(
            not isinstance(o, dict) or o.get("name") != output_name for o in outputs
        ):
            raise ApiError(f"outputs may only request '{output_name}'")

    inputs = payload.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != 1 or not isinstance(inputs[0], dict):
        raise ApiError("inputs must be an array with exactly one tensor")
    tensor = inputs[0]
    if tensor.get("name") != input_name:
        raise ApiError(f"input name must be '{input_name}'")
    if tensor.get("datatype") != "FP32":
        raise ApiError("datatype must be FP32")

    shape = tensor.get("shape")
    if (not isinstance(shape, list) or len(shape) != len(sample_shape) + 1
            or not all(_is_int(d) for d in shape)
            or tuple(shape[1:]) != sample_shape or not 1 <= shape[0] <= max_batch):
        raise ApiError(f"shape must be [N, {', '.join(map(str, sample_shape))}], 1<=N<={max_batch}")

    values = _flatten(tensor.get("data"), shape)
    return request_id, np.array(values, dtype=np.float32).reshape(shape)
