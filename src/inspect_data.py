
import pandas as pd

# Load patient dataset
file_path = "data/patient_records.csv"

df = pd.read_csv(file_path)

print("\n========== VAXIGUARD DATASET INSPECTION ==========")

print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Column Names:")
print(df.columns.tolist())

print("\n3. First 5 Records:")
print(df.head())

print("\n4. Missing Values:")
print(df.isnull().sum())

print("\n5. Duplicate Records:")
print(df.duplicated().sum())

print("\n6. Dataset Information:")
print(df.info())

print("\n7. Prior Reaction History Distribution:")
print(df["Prior_Reaction_History"].value_counts(dropna=False))

print("\n8. Reaction Score Distribution:")
print(df["Reaction_Score"].value_counts())

print("\n9. Statistical Summary:")
print(df.describe())