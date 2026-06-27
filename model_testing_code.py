"""
Core prediction pipeline for pneumonia classification.

Pipeline:
1. Preprocess the uploaded X-ray image (CLAHE contrast enhancement,
   Gaussian blur, Canny edge detection, HSV blending).
2. Extract deep features using a pretrained ResNet50 (ImageNet weights).
3. Classify the extracted features using a trained Random Forest model.
"""

import os
import numpy as np
import cv2
import joblib
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load ResNet50 once at import time for feature extraction
resnet_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')


def preprocess_single_image(input_image_path, output_image_path, target_size=(75, 75)):
    """
    Preprocess a single image and save the result.
    Applies grayscale conversion, CLAHE contrast enhancement, Gaussian blur,
    Canny edge detection, and HSV blending.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    image = cv2.imread(input_image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {input_image_path}")

    image = cv2.resize(image, target_size)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe_enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(clahe_enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    combined = cv2.addWeighted(hsv_image, 0.7, edges_colored, 0.3, 0)

    cv2.imwrite(output_image_path, combined)


def predict_image(image_path):
    """Extract ResNet50 features from an image and classify with the Random Forest model."""
    image = load_img(image_path, target_size=(224, 224))
    image_array = img_to_array(image)
    image_array = preprocess_input(image_array)
    image_array = np.expand_dims(image_array, axis=0)

    feature = resnet_model.predict(image_array).flatten()
    model = joblib.load("random_forest_model.pkl")
    prediction = model.predict([feature])
    return prediction[0]


def dis_predictor(img):
    """Run the full preprocessing + prediction pipeline on an input image path."""
    output_image_path = "output.png"
    preprocess_single_image(img, output_image_path)

    result = predict_image(output_image_path)
    print("Predicted Class:", result)

    return result
