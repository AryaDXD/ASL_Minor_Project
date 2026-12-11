"""Pydantic v2 schemas for IntermediateRecord v1.0 and LLM interpretation responses."""

from __future__ import annotations

from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LOW_CONFIDENCE_THRESHOLD = 0.70


class IntermediateToken(BaseModel):
    """Single recognized fingerspelled word or isolated vocabulary gloss."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    type: Literal["fingerspell", "gloss"]
    value: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    timestamp: int = Field(ge=0)
    source: Literal["fingerspelling_buffer", "wlasl100_vocab"]
    edited_by_user: bool = False
    original_value: Optional[str] = Field(default=None, max_length=64)
    letter_confidences: Optional[List[Annotated[float, Field(ge=0.0, le=1.0)]]] = None
    is_low_confidence: Optional[bool] = None

    @field_validator("value", mode="before")
    @classmethod
    def strip_value(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v

    @model_validator(mode="after")
    def validate_provenance_and_confidence(self) -> "IntermediateToken":
        if self.edited_by_user and self.confidence != 1.0:
            raise ValueError("edited_by_user=True requires confidence == 1.0")
        expected_low = (not self.edited_by_user) and (
            self.confidence < LOW_CONFIDENCE_THRESHOLD
        )
        if self.is_low_confidence is None:
            self.is_low_confidence = expected_low
        elif self.is_low_confidence != expected_low:
            raise ValueError(
                "is_low_confidence is inconsistent with confidence and edited_by_user"
            )
        return self


class IntermediateRecord(BaseModel):
    """Versioned intermediate representation (INT-01) sent to /api/v1/interpret."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    tokens: List[IntermediateToken] = Field(min_length=1, max_length=50)


class LLMInterpretationPayload(BaseModel):
    """Structured JSON payload expected from the constrained ASL LLM."""

    model_config = ConfigDict(extra="forbid")

    interpretation: str = Field(min_length=1)
    ambiguity_notes: List[str] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    low_confidence_tokens: List[str] = Field(default_factory=list)

    @field_validator("interpretation", mode="before")
    @classmethod
    def strip_interpretation(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v


class InterpretResponse(LLMInterpretationPayload):
    """API response returned by POST /api/v1/interpret."""

    model_config = ConfigDict(extra="forbid")

    model: str
    mock_mode: bool
