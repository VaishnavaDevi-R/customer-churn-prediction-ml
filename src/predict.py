import joblib
import pandas as pd

model = joblib.load("models/model.pkl")
columns = joblib.load("models/columns.pkl")

def predict_churn(input_dict):
    df = pd.DataFrame([input_dict])

    # Remove unwanted column if exists
    df = df.drop(columns=["Churn"], errors="ignore")

    # One-hot encoding
    df = pd.get_dummies(df)

    # Match training columns
    df = df.reindex(columns=columns, fill_value=0)

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return pred, prob