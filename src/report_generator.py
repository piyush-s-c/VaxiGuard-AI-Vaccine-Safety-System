
"""
VaxiGuard - Educational AI Report Generator
Module 4: ML + RAG + Gemini API + Pydantic

Uses the same BGE embedding model and subsection retrieval
collection as Module 3.

Educational demonstration only.
Not intended for real-world medical decisions.
"""

import json
import time
from pathlib import Path

import chromadb
import joblib
import pandas as pd

from sentence_transformers import SentenceTransformer

from src import rag_system
from src.report_schema import VaccineSafetyReport
from src.llm_report import generate_llm_report, DISCLAIMER


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "patient_records_clean.csv"
MODEL_PATH = BASE_DIR / "outputs" / "risk_model.joblib"

CHROMA_PATH = BASE_DIR / "outputs" / "chroma_store"

# Use the subsection collection from Module 3.
COLLECTION_NAME = rag_system.PASSAGE_COLLECTION_NAME

# Use exactly the same embedding model as Module 3.
EMBEDDING_MODEL = rag_system.MODEL_NAME

REPORT_DIR = BASE_DIR / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LATENCY_PATH = BASE_DIR / "outputs" / "latency_metrics.json"

FEATURE_COLUMNS = [
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History"
]


# ==========================================
# 2. LOAD EXISTING ML MODEL
# ==========================================

def load_risk_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    print("Loading trained ML model...")

    model = joblib.load(MODEL_PATH)

    print("ML model loaded successfully!")

    return model


# ==========================================
# 3. LOAD EXISTING PATIENT DATA
# ==========================================

def load_patient_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Patient dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    missing = [
        column for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required patient columns: {missing}"
        )

    if df.empty:
        raise ValueError("Patient dataset is empty.")

    return df


# ==========================================
# 4. CONNECT TO EXISTING RAG DATABASE
# ==========================================

def connect_rag():

    if not CHROMA_PATH.exists():
        raise FileNotFoundError(
            "ChromaDB not found. Run src.rag_system first."
        )

    print("\nConnecting to existing ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )
    except Exception as error:
        raise ValueError(
            f"RAG passage collection '{COLLECTION_NAME}' "
            "was not found. Run src.rag_system first."
        ) from error

    if collection.count() == 0:
        raise ValueError("RAG passage collection is empty.")

    print("RAG database connected!")
    print("Collection:", COLLECTION_NAME)
    print("Stored passages:", collection.count())

    print("\nLoading matching embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Embedding model loaded:", EMBEDDING_MODEL)

    return collection, embedding_model


# ==========================================
# 5. RETRIEVE SAFETY GUIDELINES
# ==========================================

def retrieve_guidelines(
    collection,
    embedding_model,
    query
):

    # Reuse the shared retrieval implementation from Module 3.
    retrieved, latency = rag_system.retrieve_guidelines(
        collection=collection,
        embedding_model=embedding_model,
        query=query,
        top_k=rag_system.TOP_K
    )

    return retrieved, latency


# ==========================================
# 6. LOCAL PYDANTIC VALIDATION
# ==========================================

def validate_report(report_data):

    for attempt in range(2):

        try:

            report = VaccineSafetyReport.model_validate(
                report_data
            )

            print("Pydantic validation successful!")

            return report

        except Exception as error:

            print(
                f"Validation attempt {attempt + 1} failed:"
            )
            print(error)

            if attempt == 0:

                print("Applying safe educational fallback...")

                report_data = {
                    "Eligible_For_Vaccine": False,
                    "Recommended_Dose_mg": 0.0,
                    "Reasoning_Steps": [
                        "The report was regenerated using "
                        "safe educational fallback content."
                    ],
                    "FDA_Safety_Warnings_Cited": [
                        "Safety guideline retrieval requires "
                        "manual review."
                    ],
                    "Disclaimer": DISCLAIMER
                }

    raise ValueError(
        "Report validation failed after one retry."
    )


# ==========================================
# 7. SAVE JSON REPORT
# ==========================================

def save_json_report(report):

    output_path = REPORT_DIR / "vaxiguard_report.json"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report.model_dump(),
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nJSON report saved:", output_path)


# ==========================================
# 8. SAVE MARKDOWN REPORT
# ==========================================

def save_markdown_report(
    report,
    predicted_score,
    retrieved_guidelines,
    prediction_latency,
    rag_latency
):

    output_path = REPORT_DIR / "vaxiguard_report.md"

    lines = [
        "# VaxiGuard Educational Safety Report",
        "",
        "## 1. ML Prediction",
        "",
        f"- Predicted Reaction Score: {predicted_score}",
        f"- Prediction Time: {prediction_latency:.6f} seconds",
        "",
        "## 2. Retrieved Safety Guidelines",
        ""
    ]

    for index, item in enumerate(
        retrieved_guidelines,
        start=1
    ):

        lines.extend([
            f"### Retrieved Passage {index}",
            f"**Section:** {item['section']}",
            f"**Subsection:** {item['subsection']}",
            "",
            item["text"],
            ""
        ])

    lines.extend([
        f"RAG Retrieval Time: {rag_latency:.6f} seconds",
        "",
        "## 3. Gemini-Generated Structured Report",
        "",
        f"- **Eligible For Vaccine:** "
        f"{report.Eligible_For_Vaccine}",
        f"- **Recommended Dose (mg):** "
        f"{report.Recommended_Dose_mg}",
        "",
        "### Reasoning Steps",
        ""
    ])

    for item in report.Reasoning_Steps:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "### Safety Guideline References",
        ""
    ])

    for warning in report.FDA_Safety_Warnings_Cited:
        lines.append(f"- {warning}")

    lines.extend([
        "",
        "## 4. Disclaimer",
        "",
        report.Disclaimer,
        "",
        "---",
        "VaxiGuard | Educational AI Internship Project"
    ])

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print("Markdown report saved:", output_path)


# ==========================================
# 9. SAVE LATENCY METRICS
# ==========================================

def save_latency_metrics(
    prediction_latency,
    rag_latency,
    gemini_latency,
    total_latency
):

    metrics = {
        "ML_Prediction_Seconds": round(
            prediction_latency, 6
        ),
        "RAG_Retrieval_Seconds": round(
            rag_latency, 6
        ),
        "Gemini_Generation_Seconds": round(
            gemini_latency, 6
        ),
        "Total_Workflow_Seconds": round(
            total_latency, 6
        )
    }

    LATENCY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        LATENCY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nLatency metrics saved:", LATENCY_PATH)

    return metrics


# ==========================================
# 10. MAIN WORKFLOW
# ==========================================

def main():

    workflow_start = time.perf_counter()

    print("\n========== VAXIGUARD REPORT GENERATION ==========\n")

    # Load ML model and patient dataset.

    model = load_risk_model()

    df = load_patient_data()

    # Select first demonstration record.

    patient = df.iloc[[0]]

    patient_features = patient[
        FEATURE_COLUMNS
    ].copy()

    print("\nDemonstration record selected.")

    # Run ML prediction.

    start_time = time.perf_counter()

    prediction = model.predict(
        patient_features
    )

    prediction_latency = (
        time.perf_counter() - start_time
    )

    predicted_score = int(prediction[0])

    print("\nML prediction completed!")
    print("Predicted Reaction Score:", predicted_score)

    # Build RAG retrieval query.

    query = (
        "What safety precautions, contraindications, "
        "and adverse reaction monitoring guidance "
        "are relevant to vaccine safety?"
    )

    # Connect to the matching RAG database.

    collection, embedding_model = connect_rag()

    # Retrieve passages using Module 3's shared function.

    retrieved_guidelines, rag_latency = retrieve_guidelines(
        collection,
        embedding_model,
        query
    )

    print(
        "\nRetrieved guideline passages:",
        len(retrieved_guidelines)
    )

    if not retrieved_guidelines:
        raise ValueError(
            "No safety guideline passages were retrieved."
        )

    # Generate Gemini report.

    print("\n========== GEMINI LLM REPORT GENERATION ==========")

    gemini_start = time.perf_counter()

    gemini_report = generate_llm_report(
        predicted_score,
        retrieved_guidelines
    )

    gemini_latency = (
        time.perf_counter() - gemini_start
    )

    # Validate the returned report locally.

    report = validate_report(
        gemini_report.model_dump()
    )

    # Save report outputs.

    save_json_report(report)

    save_markdown_report(
        report,
        predicted_score,
        retrieved_guidelines,
        prediction_latency,
        rag_latency
    )

    total_latency = (
        time.perf_counter() - workflow_start
    )

    save_latency_metrics(
        prediction_latency,
        rag_latency,
        gemini_latency,
        total_latency
    )

    print("\n========== REPORT GENERATION COMPLETED ==========")

    print(
        "\nDISCLAIMER: Educational project only. "
        "Not intended for medical decisions."
    )


if __name__ == "__main__":
    main()
