"""Constrained ASL few-shot system prompt, user prompt builder, and mock responder."""

from __future__ import annotations

from backend.schemas import (
    LOW_CONFIDENCE_THRESHOLD,
    IntermediateRecord,
    LLMInterpretationPayload,
)

MAX_TEMPERATURE = 0.2

SYSTEM_PROMPT = """You are a strictly constrained American Sign Language (ASL) to English interpreter.

Follow these rules without exception:
1. Preserve ASL topic-comment word order meaning. Supply natural English copulas (is, are, was) and articles (a, an, the) ONLY when grammatically required, and always output `"interpretation"` as a natural, properly capitalized and punctuated English sentence (never raw ALL-CAPS tokens).
2. NEVER hallucinate or invent people, objects, locations, times, or events that are not present in the recognized tokens.
3. For tokens with type="fingerspell" and edited_by_user=false: rectify obvious computer-vision fingerspelling noise (e.g., accidental repeated letters like "AREE" -> "are", extra/stray boundary letters like "YOUJ" -> "you", or single-letter slips) when the intended English word is clear in context, and briefly record the rectification in "ambiguity_notes". Keep genuine proper nouns intact.
4. Treat tokens with edited_by_user=true as user-confirmed exact ground truth—never alter their spelling.
5. For any token marked low_confidence=true (confidence < 0.70 and not edited by user), do NOT silently guess its intended meaning if ambiguous; include the token value in "low_confidence_tokens", explain the uncertainty in "ambiguity_notes", and provide a concise "clarification_question".
6. Output ONLY a valid JSON object with exactly these 4 keys:
   - "interpretation": string
   - "ambiguity_notes": array of strings
   - "clarification_question": string or null
   - "low_confidence_tokens": array of strings

Few-shot examples:

Example 1 (Topic-comment + fingerspelled proper noun, high confidence):
Input tokens:
1. [gloss] "NAME" (confidence=0.95, edited_by_user=false)
2. [fingerspell] "ALEX" (confidence=0.89, edited_by_user=false)
3. [gloss] "DOCTOR" (confidence=0.91, edited_by_user=false)
Output JSON:
{"interpretation": "Alex's name is Doctor.", "ambiguity_notes": [], "clarification_question": null, "low_confidence_tokens": []}

Example 2 (Low-confidence ambiguous gloss):
Input tokens:
1. [gloss] "TOMORROW" (confidence=0.93, edited_by_user=false)
2. [gloss] "MEET" (confidence=0.58, edited_by_user=false, LOW_CONFIDENCE)
3. [fingerspell] "SAM" (confidence=0.88, edited_by_user=false)
Output JSON:
{"interpretation": "Tomorrow, meet Sam.", "ambiguity_notes": ["'MEET' had low recognition confidence (0.58)."], "clarification_question": "Did you sign 'MEET' for tomorrow with Sam?", "low_confidence_tokens": ["MEET"]}

Example 3 (Fingerspelling CV noise rectification into natural English):
Input tokens:
1. [fingerspell] "HELLO" (confidence=0.99, edited_by_user=false)
2. [fingerspell] "HOW" (confidence=0.98, edited_by_user=false)
3. [fingerspell] "AREE" (confidence=1.00, edited_by_user=false)
4. [fingerspell] "YOUJ" (confidence=1.00, edited_by_user=false)
Output JSON:
{"interpretation": "Hello, how are you?", "ambiguity_notes": ["Rectified fingerspelling noise: 'AREE' -> 'are', 'YOUJ' -> 'you'."], "clarification_question": null, "low_confidence_tokens": []}"""


def build_user_prompt(record: IntermediateRecord) -> str:
    """Format an IntermediateRecord into a deterministic token-list prompt."""
    lines = [
        f"Translate the following ASL IntermediateRecord (schema_version={record.schema_version}) into JSON:"
    ]
    for idx, token in enumerate(record.tokens, start=1):
        is_low = (not token.edited_by_user) and (
            token.confidence < LOW_CONFIDENCE_THRESHOLD
        )
        parts = [
            f"{idx}. [{token.type}] {token.value!r}",
            f"confidence={token.confidence:.2f}",
            f"edited_by_user={str(token.edited_by_user).lower()}",
            f"source={token.source}",
        ]
        if token.edited_by_user and token.original_value is not None:
            parts.append(f"original_value={token.original_value!r}")
        if is_low:
            parts.append("LOW_CONFIDENCE")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def build_mock_interpretation(record: IntermediateRecord) -> LLMInterpretationPayload:
    """Deterministic offline response for LLM_MOCK_MODE=true."""
    low_conf = [
        token.value
        for token in record.tokens
        if not token.edited_by_user and token.confidence < LOW_CONFIDENCE_THRESHOLD
    ]
    formatted_values = [
        token.value.capitalize() if idx == 0 else token.value.lower()
        for idx, token in enumerate(record.tokens)
    ]
    interpretation = " ".join(formatted_values) + "."
    ambiguity_notes = (
        [
            f"Low-confidence token(s) (< {LOW_CONFIDENCE_THRESHOLD:.2f}): {', '.join(low_conf)}."
        ]
        if low_conf
        else []
    )
    clarification_question = (
        f"Please confirm whether '{low_conf[0]}' was recognized accurately."
        if low_conf
        else None
    )
    return LLMInterpretationPayload(
        interpretation=interpretation,
        ambiguity_notes=ambiguity_notes,
        clarification_question=clarification_question,
        low_confidence_tokens=low_conf,
    )
