"""CNN for 48x48 grayscale face crops. Independent implementation."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = 48
# Order matters: it is the model's output order and must match app/assets/labels.txt.
LABELS = ["angry", "calm", "happy", "sad"]


class Standardize(layers.Layer):
    """Give every image mean 0 and spread 1, so overall brightness matters less."""

    def call(self, x):
        x = x - tf.reduce_mean(x, [1, 2, 3], keepdims=True)
        spread = tf.sqrt(tf.reduce_mean(tf.square(x), [1, 2, 3], keepdims=True))
        return x / (spread + 1.0)


def build_model(num_classes: int = len(LABELS)) -> keras.Model:
    """Input: raw 0-255 gray pixels. All preprocessing happens inside the model."""
    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 1), name="gray_face")
    x = layers.Cropping2D(5)(inputs)  # drop most of the hair and background
    x = Standardize()(x)
    for filters in (32, 64, 128):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion")(x)
    return keras.Model(inputs, outputs, name="emotion_cnn")
