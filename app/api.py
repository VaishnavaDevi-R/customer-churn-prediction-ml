from fastapi import FastAPI
from pydantic import BaseModel
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.predict import predict_churn

app = FastAPI()

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    Contract: str
    PaymentMethod: str

@app.get("/")
def home():
    return {"message": "Churn API running 🚀"}

@app.post("/predict")
def predict(customer: Customer):
    pred, prob = predict_churn(customer.dict())
    return {"prediction": int(pred), "churn_probability": float(prob)}