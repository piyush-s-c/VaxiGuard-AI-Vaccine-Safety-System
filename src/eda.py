
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv("data/patient_records_clean.csv")

# Create output folder
output_dir = Path("outputs/figures")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("========== VAXIGUARD EDA ==========")

# GRAPH 1: Age Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=15,
    kde=True
)

plt.title("Patient Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")
plt.tight_layout()

plt.savefig(output_dir / "age_distribution.png", dpi=150)
plt.close()

print("1. Age distribution graph saved.")

# GRAPH 2: Correlation Heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(9, 6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Patient Dataset Correlation Heatmap")
plt.tight_layout()

plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
plt.close()

print("2. Correlation heatmap saved.")

# GRAPH 3: Reaction Score Class Balance
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Reaction_Score"
)

plt.title("Reaction Score Class Distribution")
plt.xlabel("Reaction Score")
plt.ylabel("Number of Patients")
plt.tight_layout()

plt.savefig(output_dir / "class_balance.png", dpi=150)
plt.close()

print("3. Class balance graph saved.")

print("\nEDA completed successfully!")
print("All graphs saved in:", output_dir)
