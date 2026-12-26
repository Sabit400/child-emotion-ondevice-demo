"""Plumbing check on random noise. It says nothing about accuracy."""
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from emotion_cnn import IMAGE_SIZE, LABELS
from export import predict_tflite
from train import train

if __name__ == "__main__":
    app_labels = Path(__file__).parent.parent / "app" / "assets" / "labels.txt"
    assert app_labels.read_text().split() == LABELS, "app labels differ from model labels"
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for split, count in (("train", 8), ("test", 2)):
            for label in LABELS:
                folder = root / "data" / split / label
                folder.mkdir(parents=True)
                for i in range(count):
                    noise = rng.integers(0, 256, (IMAGE_SIZE, IMAGE_SIZE), np.uint8)
                    Image.fromarray(noise).save(folder / f"{i}.png")
        metrics = train(root / "data", root / "out", epochs=1, batch_size=8)
        assert metrics["test_images"] == 2 * len(LABELS)
        probs = predict_tflite(root / "out" / "emotion_model.tflite",
                               rng.uniform(0, 255, (3, IMAGE_SIZE, IMAGE_SIZE, 1)))
        assert probs.shape == (3, len(LABELS))
        assert np.allclose(probs.sum(axis=1), 1, atol=1e-3)
    print("SMOKE TEST PASSED (random noise only; not an accuracy result)")
