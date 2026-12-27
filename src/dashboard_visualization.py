
"""
VaxiGuard - Combined Dashboard Visualization

Three panels:
1. ML ROC Curve
2. Self-Attention Heatmap
3. ML, RAG and Gemini Latency Comparison

All visualizations use saved project outputs.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

ROC_PATH = BASE_DIR / "outputs" / "roc_data.csv"
ATTENTION_PATH = BASE_DIR / "outputs" / "attention_weights.npy"
LATENCY_PATH = BASE_DIR / "outputs" / "latency_metrics.json"

FIGURE_DIR = BASE_DIR / "outputs" / "figures"
DASHBOARD_PATH = FIGURE_DIR / "dashboard.png"


# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

def load_dashboard_data():

    required_files = [
        ROC_PATH,
        ATTENTION_PATH,
        LATENCY_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required dashboard input missing: {file_path}"
            )

    # Load ROC data.
    roc_data = pd.read_csv(ROC_PATH)

    required_columns = [
        "model",
        "false_positive_rate",
        "true_positive_rate"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in roc_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"ROC data missing columns: {missing_columns}"
        )

    if roc_data.empty:
        raise ValueError("ROC data is empty.")

    # Load attention weights.
    attention_weights = np.load(ATTENTION_PATH)

    if (
        attention_weights.ndim != 2
        or not np.isfinite(attention_weights).all()
    ):
        raise ValueError(
            "Attention weights must be a valid 2D matrix."
        )

    # Load measured latency metrics.
    with open(
        LATENCY_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        latency_data = json.load(file)

    # These names match report_generator.py.
    expected_metrics = [
        "ML_Prediction_Seconds",
        "RAG_Retrieval_Seconds",
        "Gemini_Generation_Seconds"
    ]

    for metric in expected_metrics:

        if metric not in latency_data:
            raise ValueError(
                f"Missing latency metric: {metric}"
            )

        value = float(latency_data[metric])

        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"Invalid latency value for {metric}: {value}"
            )

    print("Dashboard input data loaded successfully!")

    return (
        roc_data,
        attention_weights,
        latency_data
    )


# ==========================================
# 3. CREATE COMBINED DASHBOARD
# ==========================================

def create_dashboard():

    (
        roc_data,
        attention_weights,
        latency_data
    ) = load_dashboard_data()

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 6)
    )

    fig.suptitle(
        "VaxiGuard - AI Safety Analysis Dashboard",
        fontsize=17,
        fontweight="bold"
    )

    # ======================================
    # PANEL 1: ROC CURVE
    # ======================================

    ax = axes[0]

    for model_name in roc_data["model"].unique():

        model_data = roc_data[
            roc_data["model"] == model_name
        ].sort_values("false_positive_rate")

        ax.plot(
            model_data["false_positive_rate"],
            model_data["true_positive_rate"],
            linewidth=2,
            label=model_name
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="Random Classifier"
    )

    ax.set_title(
        "ML Model ROC Curve",
        fontweight="bold"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ======================================
    # PANEL 2: ATTENTION HEATMAP
    # ======================================

    ax = axes[1]

    image = ax.imshow(
        attention_weights,
        cmap="viridis",
        aspect="auto"
    )

    ax.set_title(
        "Self-Attention Heatmap",
        fontweight="bold"
    )

    ax.set_xlabel("Key Position")
    ax.set_ylabel("Query Position")

    ax.set_xticks(
        range(attention_weights.shape[1])
    )

    ax.set_yticks(
        range(attention_weights.shape[0])
    )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        label="Attention Weight"
    )

    # ======================================
    # PANEL 3: LATENCY COMPARISON
    # ======================================

    ax = axes[2]

    labels = [
        "ML Prediction",
        "RAG Retrieval",
        "Gemini Generation"
    ]

    values = [
        latency_data["ML_Prediction_Seconds"],
        latency_data["RAG_Retrieval_Seconds"],
        latency_data["Gemini_Generation_Seconds"]
    ]

    bars = ax.barh(
        labels,
        values
    )

    ax.set_xscale("log")

    ax.set_title(
        "Module Latency Comparison",
        fontweight="bold"
    )

    ax.set_xlabel(
        "Execution Time (seconds, logarithmic scale)"
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    ax.invert_yaxis()

    for bar, value in zip(bars, values):

        ax.annotate(
            f"{value:.4f} s",
            xy=(
                value,
                bar.get_y() + bar.get_height() / 2
            ),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9
        )

    # ======================================
    # FINAL LAYOUT AND SAVE
    # ======================================

    fig.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    fig.savefig(
        DASHBOARD_PATH,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nDashboard generated successfully!")
    print("Saved at:", DASHBOARD_PATH)
    print("Resolution: 200 DPI")


# ==========================================
# 4. RUN
# ==========================================

if __name__ == "__main__":
    create_dashboard()
