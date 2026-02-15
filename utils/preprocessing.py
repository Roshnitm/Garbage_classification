import numpy as np
import cv2

IMG_SIZE = (224, 224)


def preprocess_image_from_path(img_path):
    """
    Preprocess image from file path
    """
    img = cv2.imread(img_path)

    if img is None:
        raise ValueError("Image not found or path is incorrect.")

    # Convert BGR → RGB (VERY IMPORTANT)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = cv2.resize(img, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    return img


def preprocess_image_from_array(img_array):
    """
    Preprocess image from numpy array (used for webcam)
    """
    if img_array is None:
        raise ValueError("Invalid image array received.")

    # Convert BGR → RGB
    img = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

    img = cv2.resize(img, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    return img
