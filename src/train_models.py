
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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "patient_records_clean.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
FIGURES_DIR = OUTPUT_DIR / "figures"

for directory in [OUTPUT_DIR, EVALUATION_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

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
    raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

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
    "Reaction_Score",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Required columns missing: {missing_columns}")

if df["Reaction_Score"].isnull().any():
    raise ValueError("Target column contains missing values.")

print("\nColumn validation successful!")

# --------------------------------------------------
# 4. SELECT FEATURES AND TARGET
# --------------------------------------------------

feature_columns = [
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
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
    "Vaccine_Dose_mcg",
]

categorical_features = [
    "Pre_Existing_Conditions",
    "Prior_Reaction_History",
]

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)

# --------------------------------------------------
# 6. STRATIFIED TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 7. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
    ),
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
            ("classifier", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    report_text = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    report_dict = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True,
    )

    print("\nClassification Report:")
    print(report_text)

    print("Confusion Matrix:")
    print(matrix)

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    results[model_name] = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": None,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report_dict,
    }

    trained_models[model_name] = pipeline

    # Save classification report
    safe_name = model_name.lower().replace(" ", "_")

    report_path = (
        EVALUATION_DIR /
        f"{safe_name}_classification_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(f"VaxiGuard - {model_name}\n")
        file.write("Classification Report\n\n")
        file.write(report_text)
        file.write(
            "\nEducational project only. "
            "Not intended for medical decisions.\n"
        )

    # Save classification report JSON
    report_json_path = (
        EVALUATION_DIR /
        f"{safe_name}_classification_report.json"
    )

    with open(report_json_path, "w", encoding="utf-8") as file:
        json.dump(report_dict, file, indent=4)

    # Save confusion matrix CSV
    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )

    matrix_csv_path = (
        EVALUATION_DIR /
        f"{safe_name}_confusion_matrix.csv"
    )

    matrix_df.to_csv(matrix_csv_path)

    # Save confusion matrix image
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Reaction 0", "Reaction 1"],
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()

    matrix_png_path = (
        FIGURES_DIR /
        f"{safe_name}_confusion_matrix.png"
    )

    plt.savefig(matrix_png_path, dpi=200, bbox_inches="tight")
    plt.close()

    print("\nSaved classification report:", report_path)
    print("Saved confusion matrix CSV:", matrix_csv_path)
    print("Saved confusion matrix image:", matrix_png_path)

    # ROC data
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities,
    )

    auc_score = roc_auc_score(y_test, probabilities)

    results[model_name]["roc_auc"] = float(auc_score)

    for index in range(len(fpr)):
        roc_records.append({
            "model": model_name,
            "false_positive_rate": float(fpr[index]),
            "true_positive_rate": float(tpr[index]),
            "threshold": float(thresholds[index]),
        })

    print(f"ROC-AUC: {auc_score:.4f}")

# --------------------------------------------------
# 9. SELECT BEST MODEL USING F1 SCORE
# --------------------------------------------------

best_model_name = max(
    results,
    key=lambda name: results[name]["f1_score"],
)

best_model = trained_models[best_model_name]

print("\n" + "=" * 50)
print("BEST MODEL:", best_model_name)
print("Best F1 Score:", round(results[best_model_name]["f1_score"], 4))
print("=" * 50)

# --------------------------------------------------
# 10. SAVE BEST MODEL
# --------------------------------------------------

joblib.dump(best_model, MODEL_PATH)

print("\nBest model saved:", MODEL_PATH)

# --------------------------------------------------
# 11. SAVE BEST MODEL CONFUSION MATRIX
# --------------------------------------------------

best_matrix = np.array(
    results[best_model_name]["confusion_matrix"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=best_matrix,
    display_labels=["Reaction 0", "Reaction 1"],
)

display.plot(cmap="Blues", values_format="d")
plt.title(f"Selected Model: {best_model_name}")
plt.tight_layout()

best_matrix_path = FIGURES_DIR / "best_model_confusion_matrix.png"

plt.savefig(
    best_matrix_path,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print("Best model confusion matrix saved:", best_matrix_path)

# --------------------------------------------------
# 12. SAVE MODEL COMPARISON
# --------------------------------------------------

lr = results["Logistic Regression"]
rf = results["Random Forest"]

comparison_text = (
    f"Logistic Regression achieved an accuracy of {lr['accuracy']:.2%} "
    f"and an F1 score of {lr['f1_score']:.2%}. "
    f"Random Forest achieved an accuracy of {rf['accuracy']:.2%} "
    f"and an F1 score of {rf['f1_score']:.2%}. "
    f"The selected model was {best_model_name}, based on the higher "
    f"F1 score. The selected model is used for the educational "
    f"VaxiGuard prediction workflow. These results are experimental "
    f"and do not establish clinical or medical validity."
)

comparison_path = EVALUATION_DIR / "model_comparison.txt"

with open(comparison_path, "w", encoding="utf-8") as file:
    file.write("VaxiGuard - Model Comparison\n\n")
    file.write(comparison_text)
    file.write("\n")

print("Model comparison saved:", comparison_path)

# --------------------------------------------------
# 13. SAVE MODEL METRICS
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
    ),
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics_data, file, indent=4)

print("\nModel metrics saved:", METRICS_PATH)

# --------------------------------------------------
# 14. SAVE ROC DATA
# --------------------------------------------------

roc_df = pd.DataFrame(roc_records)
roc_df.to_csv(ROC_PATH, index=False)

print("\nROC data saved:", ROC_PATH)

# --------------------------------------------------
# 15. FINAL SUMMARY
# --------------------------------------------------

print("\n========== TRAINING COMPLETED ==========")

for name, metrics in results.items():
    print(f"\n{name}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

print("\nSelected model:", best_model_name)

print("\nAll evaluation artifacts saved successfully!")
print("Evaluation folder:", EVALUATION_DIR)
print("Figures folder:", FIGURES_DIR)

print(
    "\nDISCLAIMER: This model is for educational "
    "purposes only and must not be used for real "
    "medical decisions."
)
