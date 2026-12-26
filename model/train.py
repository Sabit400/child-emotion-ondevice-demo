"""Train on a folder dataset, then export TFLite, labels.txt and metrics.json.

Expected layout (tightly cropped faces you are licensed to use):
    data/{train,test}/{angry,calm,happy,sad}/*.png
Keep each person in only one of the two, or the accuracy is inflated.
test/ is never used for training; it only measures the exported model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from emotion_cnn import IMAGE_SIZE, LABELS, build_model
from export import export_tflite, predict_tflite


def load(folder: Path, shuffle: bool, batch_size: int):
    return keras.utils.image_dataset_from_directory(
        folder, class_names=LABELS, color_mode="grayscale",
        image_size=(IMAGE_SIZE, IMAGE_SIZE), batch_size=batch_size,
        shuffle=shuffle, seed=0)


def make_augmenter() -> keras.Sequential:
    """Small random changes so the model does not memorize studio photos."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.04, fill_mode="nearest"),
        keras.layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
        keras.layers.RandomZoom(0.12, fill_mode="nearest"),
        keras.layers.RandomBrightness(0.25, value_range=(0, 255)),
        keras.layers.RandomContrast(0.3, value_range=(0, 255)),
    ])


def train(data: Path, out: Path, epochs: int, batch_size: int) -> dict:
    keras.utils.set_random_seed(0)
    train_ds = load(data / "train", True, batch_size)
    test_ds = load(data / "test", False, batch_size)
    augment = make_augmenter()
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y),
                            num_parallel_calls=tf.data.AUTOTUNE)
    model = build_model()
    steps = epochs * int(train_ds.cardinality())
    rate = keras.optimizers.schedules.CosineDecay(2e-3, steps)
    model.compile(keras.optimizers.AdamW(rate, weight_decay=1e-3),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, epochs=epochs, verbose=2)

    tflite = out / "emotion_model.tflite"
    export_tflite(model, tflite)
    (out / "labels.txt").write_text("\n".join(LABELS) + "\n")

    images = np.concatenate([x.numpy() for x, _ in test_ds])
    truth = np.concatenate([y.numpy() for _, y in test_ds])
    predicted = predict_tflite(tflite, images).argmax(axis=1)
    confusion = np.zeros((len(LABELS), len(LABELS)), int)
    np.add.at(confusion, (truth, predicted), 1)
    metrics = {
        "measured_on": "exported TFLite model, test/ folder",
        "test_images": int(len(truth)),
        "accuracy": float((truth == predicted).mean()),
        "largest_class_share": float(np.bincount(truth).max() / len(truth)),
        "epochs": epochs,
        "labels": LABELS,
        "confusion_rows_true_cols_predicted": confusion.tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.out, args.epochs, args.batch_size), indent=2))
