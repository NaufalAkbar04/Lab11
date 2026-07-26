"""
FastAPI application for iris model serving
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import time
import numpy as np
from typing import List

from config import (
    API_TITLE, API_DESCRIPTION, API_VERSION,
    FEATURE_NAMES, TARGET_NAMES
)
from models import (
    IrisFeatures, IrisBatchFeatures,
    PredictionResponse, BatchPredictionResponse,
    HealthResponse
)
from utils import get_model, format_prediction

# Create FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        model = get_model()
        print("✓ Model loaded successfully on startup")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        raise

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        model = get_model()
        return HealthResponse(
            status="healthy",
            version=API_VERSION,
            models_loaded=True
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "version": API_VERSION,
                "models_loaded": False,
                "error": str(e)
            }
        )

@app.get("/info")
async def get_info():
    """Get API information"""
    return {
        "api_title": API_TITLE,
        "api_version": API_VERSION,
        "feature_names": FEATURE_NAMES,
        "target_classes": TARGET_NAMES,
        "description": API_DESCRIPTION
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(features: IrisFeatures):
    """
    Make single prediction

    Example request:
    {
        "sepal_length_cm": 5.1,
        "sepal_width_cm": 3.5,
        "petal_length_cm": 1.4,
        "petal_width_cm": 0.2
    }
    """
    try:
        # Extract features
        feature_values = np.array([
            features.sepal_length_cm,
            features.sepal_width_cm,
            features.petal_length_cm,
            features.petal_width_cm
        ]).reshape(1, -1)

        # Measure inference time
        start_time = time.time()

        # Get model and make prediction
        model = get_model()
        predictions, probabilities = model.predict(feature_values)

        inference_time = (time.time() - start_time) * 1000

        # Format response
        result = format_prediction(
            features.dict(),
            predictions[0],
            probabilities,
            inference_time
        )

        return PredictionResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(batch_features: IrisBatchFeatures):
    """
    Make batch predictions

    Example request:
    {
        "samples": [
            {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5,
             "petal_length_cm": 1.4, "petal_width_cm": 0.2},
            {"sepal_length_cm": 7.0, "sepal_width_cm": 3.2,
             "petal_length_cm": 4.7, "petal_width_cm": 1.4}
        ]
    }
    """
    try:
        if not batch_features.samples:
            raise HTTPException(status_code=400, detail="Empty samples list")

        # Extract features
        feature_values = np.array([
            [
                s.sepal_length_cm,
                s.sepal_width_cm,
                s.petal_length_cm,
                s.petal_width_cm
            ]
            for s in batch_features.samples
        ])

        # Measure inference time
        start_time = time.time()

        # Get model and make predictions
        model = get_model()
        predictions, probabilities = model.predict(feature_values)

        total_inference_time = (time.time() - start_time) * 1000

        # Format responses
        results = []
        for i, sample in enumerate(batch_features.samples):
            result = format_prediction(
                sample.dict(),
                predictions[i],
                probabilities,
                total_inference_time / len(batch_features.samples)
            )
            results.append(PredictionResponse(**result))

        return BatchPredictionResponse(
            predictions=results,
            total_inference_time_ms=total_inference_time,
            samples_count=len(batch_features.samples)
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        workers=1
    )
