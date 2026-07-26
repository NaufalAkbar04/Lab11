"""
Pydantic data models for request/response validation
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class IrisFeatures(BaseModel):
    """Input features for iris prediction"""
    sepal_length_cm: float = Field(..., gt=0, le=10)
    sepal_width_cm: float = Field(..., gt=0, le=10)
    petal_length_cm: float = Field(..., ge=0, le=10)
    petal_width_cm: float = Field(..., ge=0, le=10)

    class Config:
        schema_extra = {
            "example": {
                "sepal_length_cm": 5.1,
                "sepal_width_cm": 3.5,
                "petal_length_cm": 1.4,
                "petal_width_cm": 0.2
            }
        }

class IrisBatchFeatures(BaseModel):
    """Batch input features"""
    samples: List[IrisFeatures]

class PredictionResponse(BaseModel):
    """Single prediction response"""
    input_features: dict
    predicted_class: str
    predicted_label: int
    confidence: float
    probabilities: dict
    inference_time_ms: float

class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[PredictionResponse]
    total_inference_time_ms: float
    samples_count: int

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    models_loaded: bool
