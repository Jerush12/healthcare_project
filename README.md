# 🩺 Healthcare Patient Risk Analysis — Dashboard (Tasks 1–4)

A complete end-to-end healthcare analytics project featuring:

- **Exploratory Data Analysis (EDA)**  
- **Supervised Learning** (Test Result Prediction)  
- **Unsupervised Learning** (Billing Anomaly Detection)  
- **AI Doctor Recommendation Generator** (LLM-based)  
- **Interactive Plotly Dashboard with Sidebar & Filters**

This project integrates data engineering, machine learning, anomaly detection, and LLM-powered clinical recommendations into a single professional dashboard.

---

## 📂 Project Structure

healthcare_project/
│
├── data/
│ ├── healthcare_dataset.csv # Input dataset (not uploaded if >100MB)
│ ├── client_data.json # Reduced dataset for dashboard
│ ├── billing_rows.json
│ ├── model_sample.json
│ └── meta_filters.json
│
├── outputs/
│ └── artifacts/
│ ├── model_task2.pkl # ML model (ignored if large)
│ ├── predictions_task2.csv
│ └── anomalies_task3.csv
│
├── src/
│ ├── build_dashboard.py # Generates dashboard.html
│ ├── modeling_full.py # Task 2 ML training pipeline
│ ├── ai_api.py # Flask server for Task 4 LLM output
│ ├── plotly_utils.py # Converts Plotly figs to HTML
│ └── init.py
│
├── web/
│ ├── dashboard.html # Single-page dashboard (Tasks 1–4)
│ └── task4_interactive.html # Optional standalone Task 4 page
│
├── requirements.txt # Python dependencies
├── README.md # Documentation (this file)
└── .gitignore # Prevents large files from being committed


---

# 📌 Dataset Used

Kaggle: **Healthcare Dataset**  
Contains fields like:

- Name  
- Age  
- Gender  
- Blood Type  
- Medical Condition  
- Date of Admission  
- Doctor  
- Hospital  
- Insurance Provider  
- Billing Amount  
- Admission Type  
- Discharge Date  
- Medication  
- Test Results  

---

# 🎯 **Project Tasks Overview**

## ✅ **Task 1 — Exploratory Data Analysis (EDA)**  
Using **Plotly Interactive Charts**, dashboard displays:

- Age Distribution  
- Billing Amount (Violin + Box Plot)  
- Room Number Frequency  
- Medical Condition Frequency  
- Admission Type Frequency  

All charts update based on **client-side filters** (date range, hospital, insurer).

---

## ✅ **Task 2 — Supervised Learning (Test Result Prediction)**  
Built using classifiers such as:

- Random Forest  
- Logistic Regression  
- XGBoost (optional)

Pipeline includes:

- Data cleaning  
- Categorical encoding  
- Train-test split  
- Model training  
- Accuracy / F1 score  
- Predicted vs Actual visual comparison  
- Saved artifacts:  
  - `outputs/artifacts/model_task2.pkl`  
  - `outputs/artifacts/predictions_task2.csv`

Dashboard displays:

- **Sample Predicted vs Actual chart**
- (Model results integrated in dashboard)

---

## ✅ **Task 3 — Unsupervised Learning (Billing Anomaly Detection)**  
Using IQR / Isolation Forest to detect abnormal billing values.

Outputs include:

- `anomalies_task3.csv`
- Interactive scatter plot showing:  
  - Normal billing  
  - High anomalies  
  - Low anomalies

Dashboard includes complete anomaly visualization.

---

## ✅ **Task 4 — AI Doctor Recommendation Generator (LLM-based)**  
HTML form allows user to input:

- **Age**  
- **Medical Condition**  
- **Medication**  
- **Predicted Test Result**

Two modes:

### 1. **Local Flask Server (Full AI response)**  
Run:
```bash
python src/ai_api.py


Uses OpenAI / local model to generate clinical-style advice.

2. Fallback (Client-side doctor's note)

If Flask is offline, dashboard automatically generates a safe offline recommendation.

🚀 How to Install & Run
1️⃣ Create Virtual Environment
python -m venv .venv
.venv\Scripts\activate   # Windows

2️⃣ Install Dependencies
pip install -r requirements.txt

🧠 Task 2 — Run Machine Learning Pipeline
python src/modeling_full.py


This will generate:

outputs/artifacts/model_task2.pkl
outputs/artifacts/predictions_task2.csv

🌐 Build Dashboard (Tasks 1–4)

Run:

python src/build_dashboard.py


Generated Dashboard:

web/dashboard.html


Open it in your browser.

🧬 Task 4 — Run AI Recommendation API (Optional)
python src/ai_api.py


Default endpoint:

http://127.0.0.1:7860/generate


Dashboard auto-detects server availability.

📸 Screenshots (Optional to Replace)

Add screenshots like:

![Dashboard Screenshot](web/screenshots/dashboard_1.png)
![Modeling](web/screenshots/modeling.png)
![Anomalies](web/screenshots/anomalies.png)

⚠️ Important Notes

Large files (CSV, PKL) are not included due to GitHub 100MB limit.

Use .gitignore to avoid accidental uploads of large artifacts.

Upload dataset separately (Google Drive link or private storage).

🏁 Final Remarks

This project demonstrates:

Complete understanding of EDA, ML classification, anomaly detection,

Ability to build interactive dashboards

Ability to integrate LLM-powered AI features

Clean project structure and professional code
