
"""
Generate four additional VaxiGuard sample reports.

Uses P0002-P0005 from the cleaned demonstration dataset.
Preserves the existing vaxiguard_report.json/.md files.
Every generated report is validated before it is saved.

Educational demonstration only. Not clinical advice.
"""

import json
import time
from pathlib import Path

import pandas as pd

from src import report_generator as rg
from src.llm_report import DISCLAIMER, generate_llm_report


BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "outputs" / "reports"

FEATURE_COLUMNS = rg.FEATURE_COLUMNS

SAFETY_QUERY = (
    "Moderna mRNA vaccine safety guidelines, contraindications, "
    "precautions, warnings, and observation requirements."
)


def save_sample_report(
    report,
    patient_id,
    predicted_score,
    retrieved_guidelines,
    prediction_latency,
    rag_latency,
    generation_latency,
):
    """Save one validated report as a unique JSON and Markdown pair."""

    sample_number = int(patient_id.replace("P", ""))
    filename = f"vaxiguard_report_sample_{sample_number:02d}"

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORT_DIR / f"{filename}.json"
    markdown_path = REPORT_DIR / f"{filename}.md"

    if json_path.exists() or markdown_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing sample: {filename}"
        )

    report_data = report.model_dump()

    if (
        report_data["Eligible_For_Vaccine"] is not False
        or report_data["Recommended_Dose_mg"] != 0.0
        or report_data["Disclaimer"] != DISCLAIMER
    ):
        raise ValueError("Report failed the final safety checks.")

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report_data, file, indent=4, ensure_ascii=False)

    lines = [
        "# VaxiGuard Educational Safety Report",
        "",
        f"**Sample Patient ID:** {patient_id}",
        "",
        "## 1. ML Prediction",
        "",
        f"**Predicted Reaction Score:** {predicted_score}",
        f"**Prediction Time:** {prediction_latency:.4f} seconds",
        "",
        "## 2. Retrieved Safety Guidelines",
        "",
    ]

    for index, passage in enumerate(retrieved_guidelines, start=1):
        lines.extend([
            f"### Passage {index}",
            f"**Section:** {passage.get('section', 'Not specified')}",
            f"**Subsection:** {passage.get('subsection', 'Not specified')}",
            "",
            passage.get("text", ""),
            "",
        ])

    lines.extend([
        f"**RAG Retrieval Time:** {rag_latency:.4f} seconds",
        "",
        "## 3. Gemini-Generated Structured Report",
        "",
        f"**Generation Time:** {generation_latency:.2f} seconds",
        "",
        f"**Eligible for Vaccine:** {report.Eligible_For_Vaccine}",
        f"**Recommended Dose (mg):** {report.Recommended_Dose_mg}",
        "",
        "### Reasoning Steps",
        "",
    ])

    for step in report.Reasoning_Steps:
        lines.append(f"- {step}")

    lines.extend([
        "",
        "### FDA Safety Warnings Cited",
        "",
    ])

    for warning in report.FDA_Safety_Warnings_Cited:
        lines.append(f"- {warning}")

    lines.extend([
        "",
        "## 4. Disclaimer",
        "",
        DISCLAIMER,
        "",
        "---",
        "*VaxiGuard educational demonstration. Not for clinical use.*",
    ])

    markdown_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Saved: {json_path.name}")
    print(f"Saved: {markdown_path.name}")


def main():
    print("=" * 60)
    print("VaxiGuard - Additional Sample Report Generation")
    print("=" * 60)

    dataset = pd.read_csv(rg.DATA_PATH)

    if len(dataset) < 5:
        raise ValueError("At least five patient records are required.")

    missing_columns = [
        column for column in FEATURE_COLUMNS
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing dataset columns: {missing_columns}")

    model = rg.load_risk_model()
    collection, embedding_model = rg.connect_rag()

    # P0001 already has the original report.
    # Generate only P0002, P0003, P0004, and P0005.
    sample_rows = dataset.iloc[1:5]

    completed = 0

    for _, patient in sample_rows.iterrows():
        patient_id = str(patient["Patient_ID"])

        print(f"\nGenerating report for {patient_id}...")

        patient_features = patient[FEATURE_COLUMNS].to_frame().T

        start = time.perf_counter()
        prediction = model.predict(patient_features)
        prediction_latency = time.perf_counter() - start

        predicted_score = int(prediction[0])

        retrieved_guidelines, rag_latency = rg.retrieve_guidelines(
            collection,
            embedding_model,
            SAFETY_QUERY,
        )

        if not retrieved_guidelines:
            raise RuntimeError(
                f"No guideline passages retrieved for {patient_id}."
            )

        start = time.perf_counter()

        gemini_report = generate_llm_report(
            predicted_score,
            retrieved_guidelines,
        )

        generation_latency = time.perf_counter() - start

        validated_report = rg.validate_report(
            gemini_report.model_dump()
        )

        save_sample_report(
            report=validated_report,
            patient_id=patient_id,
            predicted_score=predicted_score,
            retrieved_guidelines=retrieved_guidelines,
            prediction_latency=prediction_latency,
            rag_latency=rag_latency,
            generation_latency=generation_latency,
        )

        completed += 1

    print("\n" + "=" * 60)
    print(f"Additional reports generated: {completed}")
    print("Each report has a JSON and Markdown pair.")
    print("=" * 60)


if __name__ == "__main__":
    main()
