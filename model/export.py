"""Keras -> TFLite conversion and evaluation helpers."""
from pathlib import Path

import numpy as np
import tensorflow as tf


def export_tflite(model, path: Path) -> None:
    """Dynamic-range quantization: 8-bit weights, float input and output."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(converter.convert())


def predict_tflite(path: Path, images: np.ndarray) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]["index"]
    out = interpreter.get_output_details()[0]["index"]
    results = []
    for image in images:
        interpreter.set_tensor(inp, image[None].astype(np.float32))
        interpreter.invoke()
        results.append(interpreter.get_tensor(out)[0].copy())
    return np.array(results)
