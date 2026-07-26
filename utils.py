"""
Utility functions for model inference
"""
import numpy as np
import onnxruntime as ort
import joblib
from pathlib import Path
import time
from typing import Dict, Tuple, List
from config import MODEL_PATH, SCALER_PATH, TARGET_NAMES

class ModelInference:
    """Singleton class for model inference"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # Load ONNX model
        self.session = ort.InferenceSession(str(MODEL_PATH))
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Load scaler
        self.scaler = joblib.load(str(SCALER_PATH))

        self._initialized = True

    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions using ONNX model

        Args:
            features: numpy array of shape (n_samples, 4)

        Returns:
            predicted_classes, probabilities
        """
        # Scale features
        features_scaled = self.scaler.transform(features)
        features_scaled = features_scaled.astype(np.float32)

        # Run inference
        outputs = self.session.run(
            self.output_names,
            {self.input_name: features_scaled}
        )

        # Extract predictions and probabilities
        probabilities = outputs[1]  # Class probabilities
        predictions = np.argmax(probabilities, axis=1)

        return predictions, probabilities

def get_model() -> ModelInference:
    """Get model inference singleton"""
    return ModelInference()

def format_prediction(
    features_dict: Dict,
    predicted_class: int,
    probabilities: np.ndarray,
    inference_time_ms: float
) -> Dict:
    """Format prediction results"""
    class_name = TARGET_NAMES[predicted_class]
    confidence = float(probabilities[0, predicted_class])

    probs_dict = {
        TARGET_NAMES[i]: float(probabilities[0, i])
        for i in range(len(TARGET_NAMES))
    }

    return {
        "input_features": features_dict,
        "predicted_class": class_name,
        "predicted_label": int(predicted_class),
        "confidence": confidence,
        "probabilities": probs_dict,
        "inference_time_ms": inference_time_ms
    }
