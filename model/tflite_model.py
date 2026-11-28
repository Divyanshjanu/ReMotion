"""
ReMotion - run a .tflite model on the CPU or on the Coral USB TPU.

TFLiteModel behaves like the Keras model inside RepClassifier:
    probs = model(batch)       # batch shape (n, 30, 102) -> (n, 4) probabilities

It hides int8 quantization: float features go in, float probabilities come out.
Works with tflite_runtime (Raspberry Pi), ai_edge_litert, or full TensorFlow (Mac).
"""
import platform

import numpy as np

EDGETPU_LIB = {"Linux": "libedgetpu.so.1", "Darwin": "libedgetpu.1.dylib",
               "Windows": "edgetpu.dll"}[platform.system()]


def _interpreter_module():
    """Pick the lightest TFLite interpreter that is installed."""
    try:
        from tflite_runtime import interpreter
        return interpreter
    except ImportError:
        pass
    try:
        from ai_edge_litert import interpreter
        return interpreter
    except ImportError:
        import tensorflow as tf
        return tf.lite


class TFLiteModel:
    def __init__(self, path, edgetpu=False):
        lite = _interpreter_module()
        delegates = [lite.load_delegate(EDGETPU_LIB)] if edgetpu else []
        self.interpreter = lite.Interpreter(model_path=str(path),
                                            experimental_delegates=delegates)
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]

    def _quantize(self, x):
        scale, zero = self.inp["quantization"]
        if self.inp["dtype"] == np.float32 or scale == 0:
            return x.astype(np.float32)
        info = np.iinfo(self.inp["dtype"])
        return np.clip(np.round(x / scale + zero), info.min, info.max).astype(self.inp["dtype"])

    def _dequantize(self, y):
        scale, zero = self.out["quantization"]
        if self.out["dtype"] == np.float32 or scale == 0:
            return y.astype(np.float32)
        return (y.astype(np.float32) - zero) * scale

    def predict_one(self, sample):
        """sample shape (30, 102) -> probabilities shape (4,)"""
        self.interpreter.set_tensor(self.inp["index"], self._quantize(sample[None]))
        self.interpreter.invoke()
        return self._dequantize(self.interpreter.get_tensor(self.out["index"]))[0]

    def __call__(self, batch, training=False):
        """Same call style as a Keras model; the model itself takes one sample at a time."""
        return np.stack([self.predict_one(np.asarray(s, dtype=np.float32)) for s in batch])
