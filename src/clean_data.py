
import pandas as pd
from pathlib import Path

# File locations
INPUT_FILE = Path("data/patient_records.csv")
OUTPUT_FILE = Path("data/patient_records_clean.csv")

# Required columns from the project PRD
REQUIRED_COLUMNS = [
    "Patient_ID",
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Reaction_Score"
]

print("========== VAXIGUARD DATA CLEANING ==========")

# 1. Load dataset
df = pd.read_csv(INPUT_FILE)

print("\nOriginal dataset shape:", df.shape)

# 2. Validate required columns
missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing from dataset: {missing_columns}"
    )

print("\nColumn validation successful!")

# 3. Check missing values before cleaning
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# 4. Impute Biomarker_Level using median
biomarker_median = df["Biomarker_Level"].median()

df["Biomarker_Level"] = (
    df["Biomarker_Level"].fillna(biomarker_median)
)

# 5. Impute Prior_Reaction_History using mode
reaction_mode = df["Prior_Reaction_History"].mode()[0]

df["Prior_Reaction_History"] = (
    df["Prior_Reaction_History"].fillna(reaction_mode)
)

# 6. Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# 7. Save cleaned dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("\nCleaning completed successfully!")
print("Biomarker median used:", biomarker_median)
print("Reaction history mode used:", reaction_mode)
print("Cleaned dataset shape:", df.shape)
print("Saved file:", OUTPUT_FILE)
