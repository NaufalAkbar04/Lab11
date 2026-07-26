"""
Configuration module for FastAPI application
"""
from pathlib import Path
from typing import List

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"

# Model configuration
MODEL_PATH = MODELS_DIR / "iris_model.onnx"
SCALER_PATH = MODELS_DIR / "iris_scaler.pkl"

# Feature configuration
FEATURE_NAMES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm"
]

TARGET_NAMES = ["setosa", "versicolor", "virginica"]

# API configuration
API_TITLE = "Iris Model API"
API_DESCRIPTION = "Production-ready ML model serving API"
API_VERSION = "1.0.0"

# Server configuration
HOST = "0.0.0.0"
PORT = 8000
DEBUG = False
