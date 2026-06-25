"""
quantize.py

Applies post-training quantization to the trained Keras model and converts
it to TensorFlow Lite (TFLite) format for mobile deployment, as described
in the project report's "Optimization Algorithm" section.

Quantization reduces weight/activation precision from 32-bit floating point
to 8-bit integers, shrinking model size and inference latency with minimal
accuracy loss - critical for on-device, real-time EEG classification.

Usage:
    python quantize.py --model_path eeg_depression_model.h5 --output_path eeg_depression_model.tflite

Requires:
    pip install tensorflow
"""

import argparse
import os

import tensorflow as tf


def quantize_model(model_path: str, output_path: str, representative_data_dir: str = None):
    model = tf.keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # If a representative dataset is provided, use full integer quantization
    # for maximum size/latency reduction (closer to the report's ~4x size drop).
    if representative_data_dir:
        def representative_dataset():
            datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)
            gen = datagen.flow_from_directory(
                representative_data_dir,
                target_size=(224, 224),
                batch_size=1,
                class_mode=None,
            )
            for _ in range(100):
                batch = next(gen)
                yield [batch.astype("float32")]

        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    original_size = os.path.getsize(model_path) / (1024 * 1024)
    quantized_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Original model size:  {original_size:.2f} MB")
    print(f"Quantized model size: {quantized_size:.2f} MB")
    print(f"Saved TFLite model to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize and convert the trained model to TFLite.")
    parser.add_argument("--model_path", default="eeg_depression_model.h5", help="Path to the trained Keras (.h5) model")
    parser.add_argument("--output_path", default="eeg_depression_model.tflite", help="Path to save the quantized .tflite model")
    parser.add_argument("--representative_data_dir", default=None, help="Optional directory of sample images for full integer quantization")
    args = parser.parse_args()

    quantize_model(args.model_path, args.output_path, args.representative_data_dir)
