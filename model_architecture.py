"""
model_architecture.py

Defines the MobileNetV2-based CNN used for binary EEG classification
(Depressed vs Non-Depressed), as described in the project report.

MobileNetV2 was chosen for its lightweight, mobile-friendly design,
balancing accuracy with the computational constraints of on-device
(Android/TFLite) inference.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


INPUT_SHAPE = (224, 224, 3)
NUM_CLASSES = 2  # Depressed / Non-Depressed


def build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES, freeze_base=True):
    """
    Builds a MobileNetV2-based classifier.

    Args:
        input_shape: shape of input spectrogram images.
        num_classes: number of output classes (2 for binary depression classification).
        freeze_base: if True, freezes MobileNetV2's pretrained weights for transfer learning.

    Returns:
        A compiled tf.keras.Model.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = not freeze_base

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=not freeze_base)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="eeg_depression_mobilenetv2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
    )

    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()
