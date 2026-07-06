"""Run: uvicorn main:app --reload"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

FEATURES = ["wheelbase", "carlength", "carwidth", "curbweight", "boreratio", "horsepower"]
scaler, poly, model = joblib.load("model.joblib")

app = FastAPI()


class Car(BaseModel):
    wheelbase: float
    carlength: float
    carwidth: float
    curbweight: float
    boreratio: float
    horsepower: float


@app.post("/predict")
def predict(car: Car):
    row = pd.DataFrame([car.model_dump()])[FEATURES]
    x_poly = poly.transform(scaler.transform(row))
    price = model.predict(x_poly)[0]
    return {"predicted_price": float(price)}