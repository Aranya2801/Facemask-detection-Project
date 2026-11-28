"""Mask classifier wrappers (Keras or TFLite) with temperature-scaled output."""
import json
from pathlib import Path

import numpy as np

from .config import CLASSES, DEFAULT_CALIBRATION, IMG_SIZE
from .metrics import softmax


def _load_temperature(path):
    p = Path(path) if path else None
    if p and p.exists():
        return float(json.load(open(p)).get("temperature", 1.0))
    return 1.0


class MaskClassifier:
    """Takes RGB float crops in [0, 255] of shape (N, S, S, 3), returns probabilities."""

    def __init__(self, model_path, calibration=DEFAULT_CALIBRATION, size=IMG_SIZE):
        self.size = size
        self.temperature = _load_temperature(calibration)
        path = str(model_path)
        if path.endswith(".tflite"):
            self._init_tflite(path)
        else:
            import keras
            import tensorflow as tf
            self._model = keras.models.load_model(path, compile=False)
            # graph mode: eager calls cost ~90 ms per frame on CPU, mostly overhead
            fn = tf.function(lambda x: self._model(x, training=False), reduce_retracing=True)
            self._run = lambda x: fn(tf.convert_to_tensor(x)).numpy()
        n_out = self._n_out()
        self.classes = CLASSES[:n_out]

    def _init_tflite(self, path):
        try:  # small runtime on edge devices, full TF otherwise
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
        it = Interpreter(model_path=path, num_threads=2)
        it.allocate_tensors()
        inp, out = it.get_input_details()[0], it.get_output_details()[0]
        self._tfl = (it, inp, out)

        def run(x):
            res = []
            for xi in x:  # converted with batch size 1
                xi = xi[None]
                if inp["dtype"] == np.int8:
                    s, z = inp["quantization"]
                    xi = np.round(xi / s + z).astype(np.int8)
                it.set_tensor(inp["index"], xi.astype(inp["dtype"]))
                it.invoke()
                o = it.get_tensor(out["index"]).astype(np.float32)
                if out["dtype"] == np.int8:
                    s, z = out["quantization"]
                    o = (o - z) * s
                res.append(o[0])
            return np.stack(res)

        self._run = run

    def _n_out(self):
        if hasattr(self, "_model"):
            return self._model.output_shape[-1]
        return int(self._tfl[2]["shape"][-1])

    def logits(self, crops_rgb):
        x = np.asarray(crops_rgb, np.float32) / 127.5 - 1.0
        if len(x) == 0:
            return np.zeros((0, len(self.classes)), np.float32)
        return self._run(x)

    def predict(self, crops_rgb):
        return softmax(self.logits(crops_rgb), self.temperature)
