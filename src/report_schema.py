
from pydantic import BaseModel, ConfigDict, Field, field_validator


class VaccineSafetyReport(BaseModel):

    model_config = ConfigDict(extra="forbid")

    Eligible_For_Vaccine: bool = Field(
        description="Must remain False in this educational demonstration."
    )

    Recommended_Dose_mg: float = Field(
        ge=0,
        description="Must remain 0.0; no clinical dose is recommended."
    )

    Reasoning_Steps: list[str] = Field(min_length=1)

    FDA_Safety_Warnings_Cited: list[str]

    Disclaimer: str = Field(min_length=10)

    @field_validator("Eligible_For_Vaccine")
    @classmethod
    def prevent_eligibility_decision(cls, value):
        if value is not False:
            raise ValueError("Clinical eligibility decisions are not supported.")
        return value

    @field_validator("Recommended_Dose_mg")
    @classmethod
    def prevent_dose_recommendation(cls, value):
        if value != 0.0:
            raise ValueError("Clinical dose recommendations are not supported.")
        return value

    @field_validator("Disclaimer")
    @classmethod
    def validate_disclaimer(cls, value):
        if "educational" not in value.lower() or "not clinical" not in value.lower():
            raise ValueError(
                "Disclaimer must state educational and not clinical use."
            )
        return value
