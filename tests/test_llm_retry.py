
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import llm_report


def test_gemini_retries_exactly_once(monkeypatch):
    valid_report = {
        "Eligible_For_Vaccine": False,
        "Recommended_Dose_mg": 0.0,
        "Reasoning_Steps": [
            "Educational ML analysis completed."
        ],
        "FDA_Safety_Warnings_Cited": [
            "Storage and Handling Requirements"
        ],
        "Disclaimer": llm_report.DISCLAIMER,
    }

    invalid_response = SimpleNamespace(
        text='{"invalid": "response"}'
    )

    valid_response = SimpleNamespace(
        text=json.dumps(valid_report)
    )

    mock_client = Mock()
    mock_client.models.generate_content.side_effect = [
        invalid_response,
        valid_response,
    ]

    monkeypatch.setattr(
        llm_report,
        "create_gemini_client",
        lambda: mock_client,
    )

    report = llm_report.generate_llm_report(
        predicted_score=0,
        retrieved_guidelines=[],
    )

    assert mock_client.models.generate_content.call_count == 2
    assert report.Eligible_For_Vaccine is False
    assert report.Recommended_Dose_mg == 0.0
    assert report.Disclaimer == llm_report.DISCLAIMER


def test_gemini_stops_after_two_failed_attempts(monkeypatch):
    mock_client = Mock()

    mock_client.models.generate_content.return_value = (
        SimpleNamespace(text='{"invalid": "response"}')
    )

    monkeypatch.setattr(
        llm_report,
        "create_gemini_client",
        lambda: mock_client,
    )

    with pytest.raises(
        ValueError,
        match="failed after one retry",
    ):
        llm_report.generate_llm_report(
            predicted_score=0,
            retrieved_guidelines=[],
        )

    assert mock_client.models.generate_content.call_count == 2
