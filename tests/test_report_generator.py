
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.report_schema import VaccineSafetyReport
from src import report_generator


def valid_report_data():
    return {
        "Eligible_For_Vaccine": False,
        "Recommended_Dose_mg": 0.0,
        "Reasoning_Steps": [
            "Educational ML prediction completed.",
            "No clinical eligibility decision is made."
        ],
        "FDA_Safety_Warnings_Cited": [
            "Storage and Handling Requirements"
        ],
        "Disclaimer": report_generator.DISCLAIMER
    }


def test_valid_report():
    report = VaccineSafetyReport(**valid_report_data())

    assert report.Eligible_For_Vaccine is False
    assert report.Recommended_Dose_mg == 0.0
    assert len(report.Reasoning_Steps) > 0


def test_clinical_dose_rejected():
    data = valid_report_data()
    data["Recommended_Dose_mg"] = 0.5

    with pytest.raises(ValidationError):
        VaccineSafetyReport(**data)


def test_negative_dose_rejected():
    data = valid_report_data()
    data["Recommended_Dose_mg"] = -1.0

    with pytest.raises(ValidationError):
        VaccineSafetyReport(**data)


def test_eligibility_decision_rejected():
    data = valid_report_data()
    data["Eligible_For_Vaccine"] = True

    with pytest.raises(ValidationError):
        VaccineSafetyReport(**data)


def test_disclaimer_required():
    data = valid_report_data()
    data["Disclaimer"] = "Report generated successfully."

    with pytest.raises(ValidationError):
        VaccineSafetyReport(**data)


def test_extra_fields_rejected():
    data = valid_report_data()
    data["Patient_Name"] = "Test Patient"

    with pytest.raises(ValidationError):
        VaccineSafetyReport(**data)


def test_validation_retries_exactly_once(monkeypatch):

    original_validator = VaccineSafetyReport.model_validate
    validation_calls = 0

    def counting_validator(data):
        nonlocal validation_calls
        validation_calls += 1

        return original_validator(data)

    monkeypatch.setattr(
        report_generator.VaccineSafetyReport,
        "model_validate",
        staticmethod(counting_validator)
    )

    invalid_data = {
        "Eligible_For_Vaccine": True,
        "Recommended_Dose_mg": 0.0,
        "Reasoning_Steps": [],
        "FDA_Safety_Warnings_Cited": [],
        "Disclaimer": "Invalid"
    }

    report = report_generator.validate_report(invalid_data)

    assert validation_calls == 2
    assert report.Eligible_For_Vaccine is False
    assert report.Recommended_Dose_mg == 0.0
    assert len(report.Reasoning_Steps) > 0


def test_disclaimer_mentions_educational_and_not_clinical():
    report = VaccineSafetyReport(**valid_report_data())

    disclaimer = report.Disclaimer.lower()

    assert "educational" in disclaimer
    assert "not clinical" in disclaimer


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
