"""Загрузка ONNX-модели и инференс средствами самого пакета onnx."""
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


class Model:
    def __init__(self, path: str) -> None:
        proto = onnx.load(path)
        onnx.checker.check_model(proto)
        weights = {t.name for t in proto.graph.initializer}
        # В старых моделях model zoo веса тоже перечислены среди входов графа
        self.input_name = next(i.name for i in proto.graph.input if i.name not in weights)
        self.output_name = proto.graph.output[0].name
        self.sample_shape = (1, 28, 28)
        self.classes = 10
        self._session = ReferenceEvaluator(proto)
        self.predict(np.zeros((1, *self.sample_shape), np.float32))  # прогрев

    def predict(self, batch: np.ndarray) -> np.ndarray:
        # MNIST-12 принимает только один объект за раз, поэтому батч идёт циклом
        rows = [self._session.run(None, {self.input_name: batch[i : i + 1]})[0]
                for i in range(len(batch))]
        return np.concatenate(rows).astype(np.float32)
