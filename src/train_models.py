
"""
VaxiGuard - Machine Learning Model Training
Module 1: Logistic Regression vs Random Forest

Educational project only.
Not intended for real-world medical decisions.
"""

import json
import warnings
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "patient_records_clean.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUTPUT_DIR / "risk_model.joblib"
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
ROC_PATH = OUTPUT_DIR / "roc_data.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\n========== VAXIGUARD MODEL TRAINING ==========\n")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# --------------------------------------------------
# 3. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "Patient_ID",
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Reaction_Score"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

if df["Reaction_Score"].isnull().any():
    raise ValueError("Target column contains missing values.")

print("\nColumn validation successful!")

# --------------------------------------------------
# 4. SELECT FEATURES AND TARGET
# --------------------------------------------------

# Patient_ID is an identifier, so it is not used
# as a machine learning feature.

feature_columns = [
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History"
]

X = df[feature_columns].copy()
y = df["Reaction_Score"].copy()

print("\nFeatures selected:", feature_columns)
print("Target variable: Reaction_Score")

# --------------------------------------------------
# 5. DEFINE PREPROCESSING
# --------------------------------------------------

numeric_features = [
    "Age",
    "Biomarker_Level",
    "Vaccine_Dose_mcg"
]

categorical_features = [
    "Pre_Existing_Conditions",
    "Prior_Reaction_History"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# --------------------------------------------------
# 6. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 7. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE
    )
}

results = {}
roc_records = []
trained_models = {}

# --------------------------------------------------
# 8. TRAIN AND EVALUATE BOTH MODELS
# --------------------------------------------------

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    # Fit preprocessing and model using training data only
    pipeline.fit(X_train, y_train)

    # Predict test data
    predictions = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    # Store results
    results[model_name] = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": matrix.tolist()
    }

    trained_models[model_name] = pipeline

    # ROC data for later dashboard
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    results[model_name]["roc_auc"] = float(auc_score)

    for index in range(len(fpr)):
        roc_records.append({
            "model": model_name,
            "false_positive_rate": float(fpr[index]),
            "true_positive_rate": float(tpr[index]),
            "threshold": float(thresholds[index])
        })

    print(f"ROC-AUC: {auc_score:.4f}")

# --------------------------------------------------
# 9. SELECT BEST MODEL USING TEST F1 SCORE
# --------------------------------------------------

best_model_name = max(
    results,
    key=lambda name: results[name]["f1_score"]
)

best_model = trained_models[best_model_name]

print("\n" + "=" * 50)
print("BEST MODEL:", best_model_name)
print(
    "Best F1 Score:",
    round(results[best_model_name]["f1_score"], 4)
)
print("=" * 50)

# --------------------------------------------------
# 10. SAVE BEST MODEL
# --------------------------------------------------

joblib.dump(best_model, MODEL_PATH)

print("\nBest model saved successfully!")
print("Model location:", MODEL_PATH)

# --------------------------------------------------
# 11. SAVE MODEL METRICS
# --------------------------------------------------

metrics_data = {
    "project": "VaxiGuard",
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "best_model": best_model_name,
    "models": results,
    "disclaimer": (
        "Educational AI project only. "
        "Not intended for clinical or medical decisions."
    )
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics_data, file, indent=4)

print("\nModel metrics saved!")
print("Metrics location:", METRICS_PATH)

# --------------------------------------------------
# 12. SAVE ROC DATA FOR DASHBOARD
# --------------------------------------------------

roc_df = pd.DataFrame(roc_records)
roc_df.to_csv(ROC_PATH, index=False)

print("\nROC data saved!")
print("ROC data location:", ROC_PATH)

# --------------------------------------------------
# 13. FINAL SUMMARY
# --------------------------------------------------

print("\n========== TRAINING COMPLETED ==========")

for name, metrics in results.items():
    print(f"\n{name}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")

print("\nSelected model:", best_model_name)

print("\nAll training outputs saved successfully!")

print(
    "\nDISCLAIMER: This model is for educational "
    "purposes only and must not be used for real "
    "medical decisions."
)
