import logging
from fastapi import FastAPI, HTTPException
from app.schemas import IrisInput, PredictionResponse
from app.model import classifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Iris ML Inference Service",
    description="A Dockerized REST API for Iris flower classification",
    version="1.0.0"
)

@app.get("/")
def root():
    return {"service": "Iris ML Inference Service", "status": "running", "docs": "/docs"}

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": classifier.model is not None,
        "classes": classifier.classes
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(input_data: IrisInput):
    """Predict the Iris flower species from measurements."""
    try:
        result = classifier.predict(
            sepal_length=input_data.sepal_length,
            sepal_width=input_data.sepal_width,
            petal_length=input_data.petal_length,
            petal_width=input_data.petal_width
        )
        logger.info(f"Predicted: {result['predicted_class']} ({result['confidence']*100:.1f}%)")
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")