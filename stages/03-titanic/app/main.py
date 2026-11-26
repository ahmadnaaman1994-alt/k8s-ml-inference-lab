
from pathlib import Path
from typing import Literal, Optional
import pickle
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

MODEL_VERSION = "v3.0"
BASE_DIR = Path(__file__).resolve().parent

# Load trained model
with open(BASE_DIR / "model.pkl", "rb") as file:
    artifact = pickle.load(file)

model = artifact["model"]
age_median = artifact["age_median"]
feature_columns = artifact["feature_columns"]

app = FastAPI(
    title="Titanic Survival Prediction API",
    version=MODEL_VERSION
)


# Input data
class Passenger(BaseModel):
    Pclass: Literal[1, 2, 3]
    Sex: Literal["male", "female"]
    Age: Optional[float] = None
    SibSp: int
    Parch: int
    Fare: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(passenger: Passenger) -> dict:

    # Create DataFrame
    X = pd.DataFrame([passenger.model_dump()])

    # Fill missing age
    X["Age"] = X["Age"].fillna(age_median)

    # Encode Sex
    X = pd.get_dummies(X, columns=["Sex"], dtype=int)

    # Match training features
    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict survival probability
    probability = float(model.predict_proba(X)[0, 1])

    return {
        "model_version": MODEL_VERSION,
        "variant": "titanic",
        "survival_probability": round(probability, 4),
        "survived": probability >= 0.5
    }
