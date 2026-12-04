from pathlib import Path

import joblib
from fastapi import FastAPI

from app.schemas import SMSRequest, SMSResponse

app = FastAPI()

# Locate the saved ML model
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "spam_classifier.pkl"
)

# Load the model once when the API starts
model = joblib.load(MODEL_PATH)


@app.get("/health")
def health_check():
    return {
        "status": "API is running"
    }


@app.post("/predict", response_model=SMSResponse)
def predict_sms(request: SMSRequest):

    # Predict the message
    prediction = model.predict([request.message])[0]

    # Get prediction probabilities
    probabilities = model.predict_proba([request.message])[0]

    # Find the Spam probability index
    spam_index = list(model.classes_).index("Spam")

    # Extract Spam probability
    spam_probability = float(probabilities[spam_index])

    return {
        "message": request.message,
        "prediction": prediction,
        "spam_probability": spam_probability
    }