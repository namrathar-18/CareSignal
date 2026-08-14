"""
Central configuration for the ML for Social Good — Mission Health pipeline.
Keeping every path / constant here means every script (training, app,
explainability) stays in sync and the whole project is reproducible.
"""
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

RAW_DATA_PATH = os.path.join(DATA_DIR, "diabetes.csv")
# New records captured live from the Streamlit "add & retrain" workflow are
# appended here. Training always reads RAW + LIVE together, so the model
# keeps learning from the most recent data without ever touching RAW_DATA_PATH.
LIVE_DATA_PATH = os.path.join(DATA_DIR, "live_feedback.csv")

BASELINE_MODEL_PATH = os.path.join(MODEL_DIR, "baseline_decision_tree.joblib")
BAGGING_MODEL_PATH = os.path.join(MODEL_DIR, "bagging_rf.joblib")
BOOSTING_MODEL_PATH = os.path.join(MODEL_DIR, "boosting_xgb.joblib")
VOTING_MODEL_PATH = os.path.join(MODEL_DIR, "voting_ensemble.joblib")
STACKING_MODEL_PATH = os.path.join(MODEL_DIR, "stacking_ensemble.joblib")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
METRICS_PATH = os.path.join(REPORT_DIR, "metrics.json")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")

for d in (DATA_DIR, MODEL_DIR, FIG_DIR, REPORT_DIR):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Data dictionary
# ---------------------------------------------------------------------------
TARGET = "Outcome"

RAW_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

# These columns use 0 as a placeholder for "not recorded" in this dataset —
# a value of 0 mmHg blood pressure or 0 BMI is not biologically possible.
# Treating them as missing (NaN) instead of literal zero is the single most
# important, defensible preprocessing decision in this pipeline.
ZERO_AS_MISSING_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

ENGINEERED_FEATURES = [
    "Glucose_to_Age", "BMI_Age_interaction", "Insulin_Glucose_ratio",
    "Pregnancies_Age_ratio", "Glucose_BMI_interaction",
]

BMI_BINS = [0, 18.5, 25, 30, 100]
BMI_LABELS = ["Underweight", "Normal", "Overweight", "Obese"]

GLUCOSE_BINS = [0, 100, 125, 300]
GLUCOSE_LABELS = ["Normal", "Prediabetes", "Diabetes_range"]

AGE_BINS = [0, 30, 45, 60, 120]
AGE_LABELS = ["Young", "Middle_aged", "Senior", "Elderly"]

CATEGORICAL_FEATURES = ["BMI_Category", "Glucose_Category", "Age_Group"]

ALL_MODEL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES + CATEGORICAL_FEATURES
