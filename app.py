"""MotherCare AI - backend.
Run: uvicorn app:app --reload   (after python train.py)
ML model + clinical safety rules. Final level = the WORSE of the two.
This is screening support, not a diagnosis.
"""
from typing import List
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="MotherCare AI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
model = joblib.load("risk_model.joblib")

ORDER = ["low", "moderate", "high", "emergency"]
ML_MAP = {"low risk": "low", "mid risk": "moderate", "high risk": "high"}
DANGER = {"bleed", "head", "fit", "move", "fluid", "fever", "pain", "breath"}


class Patient(BaseModel):
    age: float
    systolic: float
    diastolic: float
    sugar_mgdl: float            # fasting sugar, mg/dL (app unit)
    hb: float                    # g/dL (not in the dataset -> handled by rules)
    temp_f: float = 98.6
    heart_rate: float = 80
    symptoms: List[str] = []


def rule_level(p: Patient):
    level, why = "low", []

    def bump(l, msg):
        nonlocal level
        why.append(msg)
        if ORDER.index(l) > ORDER.index(level):
            level = l

    if DANGER & set(p.symptoms):
        bump("emergency", "danger symptom reported")
    if p.systolic >= 160 or p.diastolic >= 110:
        bump("emergency", "severe high BP")
    elif p.systolic >= 140 or p.diastolic >= 90:
        bump("high", "high BP")
    if p.hb < 7:
        bump("emergency", "severe anaemia")
    elif p.hb < 11:
        bump("moderate" if p.hb >= 9 else "high", "anaemia")
    if p.sugar_mgdl >= 126:
        bump("high", "high sugar")
    elif p.sugar_mgdl >= 92:
        bump("moderate", "borderline sugar")
    if p.age < 18 or p.age > 35:
        bump("moderate", "age risk")
    return level, why


@app.post("/assess")
def assess(p: Patient):
    # dataset stores blood sugar in mmol/L -> convert from mg/dL
    row = pd.DataFrame([{
        "Age": p.age, "SystolicBP": p.systolic, "DiastolicBP": p.diastolic,
        "BS": p.sugar_mgdl / 18.0, "BodyTemp": p.temp_f, "HeartRate": p.heart_rate,
    }])
    proba = dict(zip(model.classes_, model.predict_proba(row)[0].round(3).tolist()))
    ml = ML_MAP[model.predict(row)[0]]
    rules, why = rule_level(p)
    final = max(ml, rules, key=ORDER.index)
    return {"level": final, "ml_level": ml, "rule_level": rules,
            "probabilities": proba, "reasons": why,
            "disclaimer": "Screening only, not a diagnosis. Consult a doctor."}
