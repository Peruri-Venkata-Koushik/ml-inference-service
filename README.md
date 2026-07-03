# 🌸 Iris ML Inference Service

A production-ready, Dockerized REST API for serving machine learning model predictions.  
Built with FastAPI + Scikit-learn, packaged with Docker.

## Architecture

```
HTTP Request → FastAPI → Random Forest Model → JSON Response
```

## Quick Start

### With Docker (Recommended)
```bash
docker-compose up --build
```
Service runs at: http://localhost:8000

### Locally
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python train_model.py
uvicorn app.main:app --reload
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Service info |
| GET | `/health` | Health check |
| POST | `/predict` | Make prediction |
| GET | `/docs` | Interactive docs |

## Example

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Response:
```json
{
  "predicted_class": "setosa",
  "class_index": 0,
  "confidence": 0.99,
  "all_probabilities": {"setosa": 0.99, "versicolor": 0.01, "virginica": 0.0}
}
```

## Run Tests
```bash
python train_model.py
pytest tests/ -v
```

## Tech Stack
- **FastAPI** — Web framework
- **Scikit-learn** — Random Forest classifier
- **Docker** — Containerization
- **Pydantic** — Data validation
- **Pytest** — Testing

## Model
Trained on the classic Iris dataset. Classifies flowers into:
- `setosa`
- `versicolor`  
- `virginica`

Accuracy: ~97% on test set