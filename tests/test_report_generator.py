
import json

import pytest

from src import report_generator
from src.llm_report import DISCLAIMER
from src.report_schema import VaccineSafetyReport


def valid_report_data():
    return {
        "Eligible_For_Vaccine": False,
        "Recommended_Dose_mg": 0.0,
        "Reasoning_Steps": [
            "This is an educational demonstration.",
            "A qualified healthcare professional must review safety."
        ],
        "FDA_Safety_Warnings_Cited": [
            "Review official vaccine safety guidance."
        ],
        "Disclaimer": DISCLAIMER
    }


def test_valid_report_passes_validation():
    report = VaccineSafetyReport.model_validate(valid_report_data())
    assert report.Eligible_For_Vaccine is False
    assert report.Recommended_Dose_mg == 0.0
    assert len(report.Reasoning_Steps) >= 1


def test_nonzero_dose_is_rejected():
    data = valid_report_data()
    data["Recommended_Dose_mg"] = 10.0
    with pytest.raises(Exception):
        VaccineSafetyReport.model_validate(data)


def test_negative_dose_is_rejected():
    data = valid_report_data()
    data["Recommended_Dose_mg"] = -1.0
    with pytest.raises(Exception):
        VaccineSafetyReport.model_validate(data)


def test_eligible_true_is_rejected():
    data = valid_report_data()
    data["Eligible_For_Vaccine"] = True
    with pytest.raises(Exception):
        VaccineSafetyReport.model_validate(data)


def test_invalid_disclaimer_is_rejected():
    data = valid_report_data()
    data["Disclaimer"] = "This is safe."
    with pytest.raises(Exception):
        VaccineSafetyReport.model_validate(data)


def test_extra_fields_are_rejected():
    data = valid_report_data()
    data["Unexpected_Field"] = "Not allowed"
    with pytest.raises(Exception):
        VaccineSafetyReport.model_validate(data)


def test_validate_report_returns_valid_report():
    report = report_generator.validate_report(valid_report_data())
    assert isinstance(report, VaccineSafetyReport)
    assert report.Eligible_For_Vaccine is False
    assert report.Recommended_Dose_mg == 0.0


def test_validate_report_uses_safe_fallback_for_invalid_data():
    invalid_data = {
        "Eligible_For_Vaccine": True,
        "Recommended_Dose_mg": 50.0,
        "Reasoning_Steps": [],
        "FDA_Safety_Warnings_Cited": [],
        "Disclaimer": "Invalid"
    }

    report = report_generator.validate_report(invalid_data)

    assert isinstance(report, VaccineSafetyReport)
    assert report.Eligible_For_Vaccine is False
    assert report.Recommended_Dose_mg == 0.0
    assert "educational" in report.Disclaimer.lower()


def test_save_json_report(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator, "REPORT_DIR", tmp_path)
    report = VaccineSafetyReport.model_validate(valid_report_data())

    report_generator.save_json_report(report)

    output_file = tmp_path / "vaxiguard_report.json"
    assert output_file.exists()

    with open(output_file, "r", encoding="utf-8") as file:
        saved_data = json.load(file)

    assert saved_data["Eligible_For_Vaccine"] is False
    assert saved_data["Recommended_Dose_mg"] == 0.0


def test_save_markdown_report(tmp_path, monkeypatch):
    monkeypatch.setattr(report_generator, "REPORT_DIR", tmp_path)
    report = VaccineSafetyReport.model_validate(valid_report_data())

    retrieved_guidelines = [
        {
            "text": "Example educational safety guideline passage.",
            "section": "Section 1",
            "subsection": "Example subsection"
        }
    ]

    report_generator.save_markdown_report(
        report=report,
        predicted_score=0,
        retrieved_guidelines=retrieved_guidelines,
        prediction_latency=0.01,
        rag_latency=0.02
    )

    output_file = tmp_path / "vaxiguard_report.md"
    assert output_file.exists()

    content = output_file.read_text(encoding="utf-8")

    assert "# VaxiGuard Educational Safety Report" in content
    assert "Predicted Reaction Score: 0" in content
    assert "**Recommended Dose (mg):** 0.0" in content
    assert "Example educational safety guideline passage." in content
    assert "## 4. Disclaimer" in content
