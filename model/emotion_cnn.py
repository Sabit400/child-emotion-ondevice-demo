"""Small CNN for 48x48 grayscale face crops. Independent implementation."""
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = 48
# Order matters: it is the model's output order and must match app/assets/labels.txt.
LABELS = ["angry", "calm", "happy", "sad"]


def build_model(num_classes: int = len(LABELS)) -> keras.Model:
    """Input: raw 0-255 gray pixels. Scaling to 0-1 happens inside the model."""
    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 1), name="gray_face")
    x = layers.Rescaling(1 / 255.0)(inputs)
    for filters in (16, 32, 64):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion")(x)
    return keras.Model(inputs, outputs, name="emotion_cnn")
