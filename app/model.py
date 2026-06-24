import pickle
import numpy as np
import logging
from typing import Dict

logger = logging.getLogger(__name__)

class IrisClassifier:
    def __init__(self, model_path: str = "models/model.pkl"):
        self.model = None
        self.classes = None
        self.model_path = model_path
        self.load_model()

    def load_model(self):
        logger.info(f"Loading model from {self.model_path}...")
        try:
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.classes = data["classes"]
            logger.info("Model loaded successfully!")
        except FileNotFoundError:
            logger.error("Model not found! Run: python train_model.py")
            raise

    def predict(self, sepal_length: float, sepal_width: float,
                petal_length: float, petal_width: float) -> Dict:
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        class_index  = int(self.model.predict(features)[0])
        probabilities = self.model.predict_proba(features)[0]

        all_probs = {
            cls: round(float(prob), 4)
            for cls, prob in zip(self.classes, probabilities)
        }

        return {
            "predicted_class": self.classes[class_index],
            "class_index":     class_index,
            "confidence":      round(float(probabilities[class_index]), 4),
            "all_probabilities": all_probs
        }

# Single instance shared across the app
classifier = IrisClassifier()