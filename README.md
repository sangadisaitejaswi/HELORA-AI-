# HELORA-AI-
# MotherCare AI – Pregnancy Maternal Health Risk Prediction System 🤰❤️

## 📌 Project Overview

MotherCare AI is an AI/ML-based maternal healthcare risk prediction system designed to assess pregnancy-related health risks using patient health parameters and symptoms.

The system uses Machine Learning and clinical safety rules to identify maternal health risk levels and provide early screening support. It aims to help pregnant women understand potential health risks and encourage timely medical consultation.

## 🎯 Objectives

- Predict maternal health risk levels using Machine Learning.
- Identify Low, Moderate, High, and Emergency risk categories.
- Analyze important health parameters such as blood pressure, blood sugar, age, body temperature, and heart rate.
- Consider symptoms and clinical safety rules during risk assessment.
- Support early identification of potential pregnancy-related health risks.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Algorithm:** Random Forest Classifier
- **Data Processing:** Pandas
- **Model Serialization:** Joblib
- **Backend Framework:** FastAPI
- **Data Validation:** Pydantic
- **Dataset:** UCI Maternal Health Risk Dataset

## 📊 Input Parameters

The system considers the following patient details:

- Age
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Blood Sugar Level
- Hemoglobin Level
- Body Temperature
- Heart Rate
- Pregnancy-related Symptoms

## ⚙️ Working Process

1. **Data Collection:** Collect maternal health information from the patient.
2. **Data Preprocessing:** Prepare health parameters for Machine Learning prediction.
3. **Model Training:** Train a Random Forest Classifier using the UCI Maternal Health Risk Dataset.
4. **Risk Prediction:** Predict maternal health risk using the trained ML model.
5. **Clinical Rule Assessment:** Evaluate additional health conditions and danger symptoms using predefined safety rules.
6. **Final Risk Assessment:** Compare ML prediction and rule-based assessment and select the higher risk level.
7. **API Response:** Return the final risk level, prediction probabilities, reasons, and safety disclaimer through FastAPI.

## 📁 Project Structure

```text
MotherCare-AI/
│
├── train.py
├── app.py
├── Maternal Health Risk Data Set.csv
├── risk_model.joblib
└── README.md
```

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MotherCare-AI
```

### Step 2: Install Required Libraries

```bash
pip install pandas scikit-learn joblib fastapi uvicorn pydantic
```

### Step 3: Train the Machine Learning Model

```bash
python train.py
```

This generates the trained model file `risk_model.joblib`.

### Step 4: Start the FastAPI Backend

```bash
uvicorn app:app --reload
```

### Step 5: Access API Documentation

Open the following URL in your browser:

```text
http://127.0.0.1:8000/docs
```

Use the `/assess` endpoint to submit patient health details and receive a risk assessment.

## 🌟 Key Features

- Machine Learning-based maternal health risk prediction.
- Rule-based clinical safety assessment.
- Four risk categories: Low, Moderate, High, and Emergency.
- Symptom-based emergency risk identification.
- Prediction probabilities and assessment reasons.
- REST API integration using FastAPI.

## 🔮 Future Enhancements

- Develop a user-friendly web or mobile application.
- Add multilingual support for better accessibility.
- Integrate hospital and doctor consultation services.
- Provide pregnancy health awareness and guidance.
- Add secure patient history management.

## ⚠️ Disclaimer

MotherCare AI is designed for preliminary health-risk screening support only. It is not a medical diagnosis system and must not replace professional medical advice, clinical evaluation, or emergency care. Always consult a qualified healthcare professional for medical decisions.

## 👩‍💻 Project Name

**MotherCare AI – AI/ML-Based Maternal Health Risk Prediction System**

Developed as a Hackathon Project ❤️
