
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from src.report_schema import VaccineSafetyReport


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

DISCLAIMER = (
    "Educational demonstration only. This report is not clinical "
    "advice, does not determine vaccine eligibility, and does not "
    "recommend vaccine doses. Consult qualified healthcare "
    "professionals and official guidance for real-world decisions."
)


# ==========================================
# 2. CREATE GEMINI CLIENT
# ==========================================

def create_gemini_client():

    if not API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Check your .env file."
        )

    return genai.Client(api_key=API_KEY)


# ==========================================
# 3. BUILD REPORT PROMPT
# ==========================================

def build_report_prompt(predicted_score, retrieved_guidelines):

    guideline_text = ""

    for index, item in enumerate(retrieved_guidelines, start=1):

        guideline_text += (
            f"\nGuideline {index}\n"
            f"Section: {item['section']}\n"
            f"Subsection: {item['subsection']}\n"
            f"Content: {item['text']}\n"
        )

    return f"""
You are generating an educational AI project report.

Use ONLY the supplied ML prediction and retrieved guideline passages.

ML PREDICTION:
Predicted Reaction Score: {predicted_score}

RETRIEVED GUIDELINES:
{guideline_text}

STRICT SAFETY RULES:

1. Eligible_For_Vaccine must always be false.
2. Recommended_Dose_mg must always be 0.0.
3. Never make a real clinical eligibility decision.
4. Never recommend or calculate a vaccine dose.
5. Do not invent medical facts or guideline references.
6. Explain that the ML prediction is a dataset classification,
   not a medical diagnosis or eligibility decision.
7. Reasoning_Steps must explain the educational result.
8. FDA_Safety_Warnings_Cited must contain only section and
   subsection references supplied above.
9. If no guideline passage is available, clearly state that
   no guideline passage was retrieved.
10. Include this exact disclaimer:

{DISCLAIMER}

Generate a structured educational report.
"""


# ==========================================
# 4. GENERATE GEMINI REPORT
# ==========================================

def generate_llm_report(predicted_score, retrieved_guidelines):

    client = create_gemini_client()

    prompt = build_report_prompt(
        predicted_score,
        retrieved_guidelines
    )

    # Build a JSON schema for Gemini.
    # Remove unsupported additionalProperties keywords
    # from nested schema objects.

    response_schema = VaccineSafetyReport.model_json_schema()

    def clean_schema(schema):

        if isinstance(schema, dict):

            schema.pop("additionalProperties", None)

            for value in schema.values():
                clean_schema(value)

        elif isinstance(schema, list):

            for item in schema:
                clean_schema(item)

        return schema

    response_schema = clean_schema(response_schema)

    print("\nSending report request to Gemini...")

    for attempt in range(2):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": response_schema,
                    "temperature": 0.2,
                }
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            report_data = json.loads(response.text)

            report = VaccineSafetyReport.model_validate(
                report_data
            )

            # Additional safety checks.

            if report.Eligible_For_Vaccine is not False:
                raise ValueError(
                    "Eligibility safety validation failed."
                )

            if report.Recommended_Dose_mg != 0.0:
                raise ValueError(
                    "Dose safety validation failed."
                )

            if report.Disclaimer != DISCLAIMER:
                raise ValueError(
                    "Disclaimer does not match required text."
                )

            print("Gemini report validated successfully!")

            return report

        except Exception as error:

            print(
                f"\nGemini report attempt {attempt + 1} failed:"
            )
            print(str(error))

            if attempt == 0:

                print("\nRetrying Gemini generation once...")

                prompt += f"""

IMPORTANT CORRECTION:
Your previous response failed validation.

Follow every safety rule exactly.
Eligible_For_Vaccine must be false.
Recommended_Dose_mg must be 0.0.
Use this exact disclaimer:

{DISCLAIMER}

Return valid JSON matching the required schema.
"""

    raise ValueError(
        "Gemini report generation failed after one retry."
    )
