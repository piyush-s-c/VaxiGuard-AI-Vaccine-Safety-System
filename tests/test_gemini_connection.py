import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from google import genai


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def test_gemini_api_connection():

    # Run this test only when explicitly requested.
    if os.getenv("RUN_GEMINI_LIVE_TEST") != "1":
        pytest.skip(
            "Live Gemini test skipped. "
            "Set RUN_GEMINI_LIVE_TEST=1 to run it."
        )

    if not API_KEY:
        pytest.fail(
            "GOOGLE_API_KEY not found. Check your .env file."
        )

    client = genai.Client(api_key=API_KEY)

    response = client.models.generate_content(
        model=MODEL,
        contents=(
            "Reply with exactly: "
            "VaxiGuard Gemini connection successful."
        ),
    )

    assert response.text is not None
    assert response.text.strip() != ""