
import os
import cloudpickle
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal


# 1. Create the application
app = FastAPI(title="Churn API")


# 2. Load the trained model at startup
MODEL_URI = os.getenv("MODEL_URI", "model")
MODEL_PATH = os.path.join(MODEL_URI, "model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = cloudpickle.load(f)

print(f"Model loaded from: {MODEL_PATH}")


# 3. Describe the expected customer data
class Customer(BaseModel):
    age: int
    salaire: float
    abonnement: Literal["Basique", "Standard", "Premium"]
    anciennete: float
    consommation: float


# 4. Health check endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


# 5. Prediction endpoint
@app.post("/predict")
def predict(customer: Customer):

    row = pd.DataFrame([customer.model_dump()])

    row = pd.get_dummies(row)

    row = row.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    result = int(model.predict(row)[0])

    return {
        "churn": result,
        "message": "The customer will leave"
        if result == 1
        else "The customer stays"
    }
