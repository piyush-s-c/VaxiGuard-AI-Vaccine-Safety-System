
"""
VaxiGuard - Educational AI Report Generator
Module 4: ML + RAG + Pydantic

Educational demonstration only.
Not intended for real-world medical decisions.
"""

import json
import time
from pathlib import Path

import joblib
import pandas as pd
import chromadb

from sentence_transformers import SentenceTransformer

from src.report_schema import VaccineSafetyReport


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "patient_records_clean.csv"
MODEL_PATH = BASE_DIR / "outputs" / "risk_model.joblib"

CHROMA_PATH = BASE_DIR / "outputs" / "chroma_store"
COLLECTION_NAME = "vaxiguard_safety_guidelines"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

REPORT_DIR = BASE_DIR / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History"
]

DISCLAIMER = (
    "Educational demonstration only. This report is not clinical "
    "advice, does not determine vaccine eligibility, and does not "
    "recommend vaccine doses. Consult qualified healthcare "
    "professionals and official guidance for real-world decisions."
)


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
            "ChromaDB not found. Run rag_system.py first."
        )

    print("\nConnecting to existing ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    if collection.count() == 0:
        raise ValueError("RAG collection is empty.")

    print("RAG database connected!")
    print("Stored chunks:", collection.count())

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Embedding model loaded!")

    return collection, embedding_model


# ==========================================
# 5. RETRIEVE SAFETY GUIDELINES
# ==========================================

def retrieve_guidelines(
    collection,
    embedding_model,
    query
):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    start_time = time.perf_counter()

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(3, collection.count())
    )

    latency = time.perf_counter() - start_time

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    retrieved = []

    for document, metadata in zip(documents, metadatas):

        if metadata.get("text_type") == "heading":
            continue

        retrieved.append({
            "text": document,
            "section": metadata.get(
                "section",
                "Unknown section"
            ),
            "subsection": metadata.get(
                "subsection",
                "Unknown subsection"
            )
        })

    return retrieved, latency


# ==========================================
# 6. EDUCATIONAL MOCK REPORT GENERATOR
# ==========================================

def generate_mock_report(
    predicted_score,
    retrieved_guidelines
):
    """
    Local mock generator.

    This is not an external LLM.
    It creates a structured educational report
    without making clinical recommendations.
    """

    reasoning = [
        (
            "The existing ML pipeline predicted reaction score "
            f"{predicted_score} for the demonstration record."
        ),
        (
            "The prediction represents the dataset's Reaction_Score "
            "classification, not vaccine eligibility."
        ),
        (
            "Retrieved safety guideline passages are included "
            "for educational reference only."
        ),
        (
            "No clinical eligibility or dosage decision is made."
        )
    ]

    warnings = []

    for item in retrieved_guidelines:

        citation = (
            f"{item['section']} - {item['subsection']}"
        )

        if citation not in warnings:
            warnings.append(citation)

    if not warnings:
        warnings.append(
            "No guideline passages were retrieved."
        )

    return {
        "Eligible_For_Vaccine": False,
        "Recommended_Dose_mg": 0.0,
        "Reasoning_Steps": reasoning,
        "FDA_Safety_Warnings_Cited": warnings,
        "Disclaimer": DISCLAIMER
    }


# ==========================================
# 7. VALIDATE WITH ONE RETRY
# ==========================================

def validate_report(report_data):

    for attempt in range(2):

        try:

            report = VaccineSafetyReport(
                **report_data
            )

            print("Pydantic validation successful!")

            return report

        except Exception as error:

            print(
                f"Validation attempt {attempt + 1} failed:"
            )
            print(error)

            if attempt == 0:

                print("Retrying report validation once...")

                # Safe fallback values for the retry.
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
# 8. SAVE JSON REPORT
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
# 9. SAVE MARKDOWN REPORT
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
        "## 3. Structured Report",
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
# 10. MAIN WORKFLOW
# ==========================================

def main():

    print("\n========== VAXIGUARD REPORT GENERATION ==========\n")

    # Load existing model and data.

    model = load_risk_model()

    df = load_patient_data()

    # Select first record for demonstration.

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

    prediction_latency = time.perf_counter() - start_time

    predicted_score = int(prediction[0])

    print("\nML prediction completed!")
    print("Predicted Reaction Score:", predicted_score)

    # Build retrieval query.

    query = (
        "What safety precautions, contraindications, "
        "and adverse reaction monitoring guidance "
        "are relevant to vaccine safety?"
    )

    # Connect to existing RAG database.

    collection, embedding_model = connect_rag()

    retrieved_guidelines, rag_latency = retrieve_guidelines(
        collection,
        embedding_model,
        query
    )

    print("\nRetrieved guideline passages:", len(retrieved_guidelines))

    # Generate educational report.

    report_data = generate_mock_report(
        predicted_score,
        retrieved_guidelines
    )

    # Validate with Pydantic.

    report = validate_report(report_data)

    # Save both formats.

    save_json_report(report)

    save_markdown_report(
        report,
        predicted_score,
        retrieved_guidelines,
        prediction_latency,
        rag_latency
    )

    print("\n========== REPORT GENERATION COMPLETED ==========")


if __name__ == "__main__":
    main()
