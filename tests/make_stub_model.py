"""Копия архитектуры MNIST-12 со случайными весами: тесты и замеры без доступа в сеть."""
import sys

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper


def build(path: str) -> None:
    rng = np.random.default_rng(0)

    def w(name, *shape):
        return numpy_helper.from_array((rng.standard_normal(shape) * 0.1).astype(np.float32), name)

    inits = [w("w1", 8, 1, 5, 5), w("b1", 8, 1, 1), w("w2", 16, 8, 5, 5), w("b2", 16, 1, 1),
             w("w3", 256, 10), w("b3", 1, 10),
             numpy_helper.from_array(np.array([1, 256], np.int64), "flat")]
    conv = dict(kernel_shape=[5, 5], strides=[1, 1], auto_pad="SAME_UPPER")
    nodes = [
        h.make_node("Conv", ["Input3", "w1"], ["c1"], **conv),
        h.make_node("Add", ["c1", "b1"], ["a1"]),
        h.make_node("Relu", ["a1"], ["r1"]),
        h.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        h.make_node("Conv", ["p1", "w2"], ["c2"], **conv),
        h.make_node("Add", ["c2", "b2"], ["a2"]),
        h.make_node("Relu", ["a2"], ["r2"]),
        h.make_node("MaxPool", ["r2"], ["p2"], kernel_shape=[3, 3], strides=[3, 3]),
        h.make_node("Reshape", ["p2", "flat"], ["f"]),
        h.make_node("MatMul", ["f", "w3"], ["m"]),
        h.make_node("Add", ["m", "b3"], ["Plus214_Output_0"]),
    ]
    graph = h.make_graph(
        nodes, "mnist_stub",
        [h.make_tensor_value_info("Input3", T.FLOAT, [1, 1, 28, 28])],
        [h.make_tensor_value_info("Plus214_Output_0", T.FLOAT, [1, 10])], inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 12)], ir_version=7)
    onnx.checker.check_model(model)
    onnx.save(model, path)


if __name__ == "__main__":
    build(sys.argv[1])
