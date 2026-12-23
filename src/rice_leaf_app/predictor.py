# Import the libraries required for model loading, image processing and predictions.

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Define the model location, expected image dimensions and output class order.

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "rice_leaf_cnn_160_doomsday.keras"

IMAGE_SIZE = 160
GREY_PADDING = 114 / 255.0

CLASS_NAMES = [
    "Healthy",
    "bacterial_leaf_blight",
    "brown_spot",
    "leaf_blast",
    "leaf_scald",
    "narrow_brown_spot",
    "neck_blast",
    "rice_hispa",
    "sheath_blight",
    "tungro",
]

# Load the trained CNN once and verify that the model file exists.

def load_prediction_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {MODEL_PATH}"
        )

    model = load_model(MODEL_PATH)

    return model


# Resize an uploaded image while preserving its aspect ratio and applying grey padding.

def preprocess_image(image_bytes):
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])
    image = tf.image.convert_image_dtype(image, tf.float32)

    original_shape = tf.shape(image)
    original_height = original_shape[0]
    original_width = original_shape[1]

    width_float = tf.cast(original_width, tf.float32)
    height_float = tf.cast(original_height, tf.float32)

    scale = tf.minimum(
        IMAGE_SIZE / width_float,
        IMAGE_SIZE / height_float
    )

    new_width = tf.cast(tf.round(width_float * scale), tf.int32)
    new_height = tf.cast(tf.round(height_float * scale), tf.int32)

    image = tf.image.resize(
        image,
        [new_height, new_width],
        method="bicubic",
        antialias=True
    )

    image = tf.clip_by_value(image, 0.0, 1.0)

    horizontal_padding = IMAGE_SIZE - new_width
    vertical_padding = IMAGE_SIZE - new_height

    left = horizontal_padding // 2
    right = horizontal_padding - left
    top = vertical_padding // 2
    bottom = vertical_padding - top

    image = tf.pad(
        image,
        [[top, bottom], [left, right], [0, 0]],
        constant_values=GREY_PADDING
    )

    return image


# Generate the predicted disease class and confidence for an uploaded image.

def predict_image(model, image_bytes):
    image = preprocess_image(image_bytes)

    image_batch = tf.expand_dims(image, axis=0)

    probabilities = model.predict(image_batch, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": probabilities
    }
