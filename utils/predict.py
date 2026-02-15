import numpy as np
import json
from tensorflow.keras.models import load_model
from utils.preprocessing import (
    preprocess_image_from_path,
    preprocess_image_from_array
)

MODEL_PATH = "models/garbage_model.h5"
CLASS_INDEX_PATH = "models/class_indices.json"

# Load model once
model = load_model(MODEL_PATH)

# Load class indices
with open(CLASS_INDEX_PATH, "r") as f:
    class_indices = json.load(f)

# Reverse mapping
index_to_class = {v: k for k, v in class_indices.items()}


def predict_from_path(img_path):
    """
    Predict from image file path
    """
    processed_img = preprocess_image_from_path(img_path)
    return _predict(processed_img)


def predict_from_array(img_array):
    """
    Predict directly from numpy array (webcam)
    """
    processed_img = preprocess_image_from_array(img_array)
    return _predict(processed_img)


def _predict(processed_img):
    """
    Internal prediction logic
    """
    predictions = model.predict(processed_img)

    predicted_index = int(np.argmax(predictions, axis=1)[0])
    confidence = float(np.max(predictions))

    predicted_class = index_to_class[predicted_index]

    return predicted_class, round(confidence * 100, 2)
