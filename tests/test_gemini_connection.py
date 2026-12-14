
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# Load environment variables from project root.
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def main():

    print("\n========== GEMINI API CONNECTION TEST ==========\n")

    if not API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY not found. Check your .env file."
        )

    print("API key detected.")
    print("Model configured:", MODEL)

    client = genai.Client(api_key=API_KEY)

    print("\nSending test request to Gemini...")

    response = client.models.generate_content(
        model=MODEL,
        contents="Reply with exactly: VaxiGuard Gemini connection successful."
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    print("\nGemini response:")
    print(response.text)

    print("\nGemini API connection successful!")


if __name__ == "__main__":
    main()
