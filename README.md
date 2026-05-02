# 🚀 Customer Churn Prediction (ML + Dashboard + API)

## 📌 Overview

This project predicts whether a customer is likely to churn using Machine Learning.
It is a complete **end-to-end data science project** including:

* 📊 Data Analysis (EDA)
* ⚙️ Feature Engineering
* 🤖 Model Training
* 🌐 FastAPI Backend
* 🎨 Interactive Streamlit Dashboard

---

## 🎯 Objective

To identify customers at risk of churn so businesses can:

* Reduce customer loss
* Improve retention strategies
* Increase revenue

---

## 🧠 Problem Type

Binary Classification:

* `1 → Churn`
* `0 → Not Churn`

---

## ⚙️ Tech Stack

* **Python**
* **Pandas, NumPy**
* **Scikit-learn**
* **Streamlit** (Dashboard)
* **FastAPI** (Backend API)
* **Plotly & Matplotlib** (Visualization)

---

## 📁 Project Structure

```bash id="23w4t8"
Customer-Churn-Prediction/
│
├── data/
│   └── churn_data.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── models/
│   ├── model.pkl
│   └── columns.pkl
│
├── app/
│   ├── dashboard.py
│   └── api.py
│
├── outputs/
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── images/
│   ├── dashboard.png
│   ├── prediction.png
│   ├── churn_distribution.png
│   ├── tenure_distribution.png
│   └── monthly_charges_vs_churn.png
│
├── requirements.txt
└── README.md
```

---

## 🔄 Workflow

Data → Cleaning → Feature Engineering → Model Training → Prediction → Dashboard/API

---

## 📊 Dataset

* 📌 **Telco Customer Churn Dataset (IBM)**
* ~7000+ rows, 20+ features
* Target column: `Churn`

---

## 📸 Screenshots

### 📊 Dashboard

![Dashboard](images/dashboard.png)

### 🔮 Prediction Result

![Prediction](images/prediction.png)

### 📈 Churn Distribution

![Churn](images/churn_distribution.png)

### 📊 Tenure Distribution

![Tenure](images/tenure_distribution.png)

### 📉 Monthly Charges vs Churn

![Charges](images/monthly_charges_vs_churn.png)

### 📊 Confusion Matrix

![Confusion](outputs/confusion_matrix.png)

### 📊 Feature Importance

![Importance](outputs/feature_importance.png)

---

## 🤖 Model

* Random Forest Classifier

---

## 📈 Results

* Achieved ~80–85% accuracy
* Successfully predicts churn probability

---

## 💡 Key Insights

* Customers with low tenure are more likely to churn
* Higher monthly charges increase churn risk
* Contract type strongly influences retention

---

## 🚀 How to Run

### 1️⃣ Install dependencies

```bash id="urk4ee"
pip install -r requirements.txt
```

### 2️⃣ Train model

```bash id="6wnnb8"
python src/train.py
```

### 3️⃣ Run dashboard

```bash id="lsdn30"
streamlit run app/dashboard.py
```

### 4️⃣ Run API

```bash id="0ppq10"
uvicorn app.api:app --reload
```

---

## 🌐 API Endpoint

* `/predict` → Predict churn probability

---

## 📊 Notebooks

* `01_data_exploration.ipynb` → Data analysis
* `02_feature_engineering.ipynb` → Data preprocessing
* `03_model_training.ipynb` → Model training

---

## 🔥 Future Improvements

* Add SHAP explainability
* Deploy on cloud
* Improve model (XGBoost / LightGBM)
* Add real-time database integration

---

## 👤 Author

**Vaishnava Devi**

---
