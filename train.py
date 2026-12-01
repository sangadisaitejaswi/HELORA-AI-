"""MotherCare AI - model training.
Dataset: UCI "Maternal Health Risk" (CSV: Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate, RiskLevel)
Put the CSV next to this file, then run: python train.py
"""
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]

df = pd.read_csv("Maternal Health Risk Data Set.csv")
X, y = df[FEATURES], df["RiskLevel"]  # RiskLevel: low risk / mid risk / high risk

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
model.fit(X_tr, y_tr)

print(classification_report(y_te, model.predict(X_te)))
joblib.dump(model, "risk_model.joblib")
print("Saved risk_model.joblib")
