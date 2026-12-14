"""Extract action items, decisions, and open questions from transcripts."""

from __future__ import annotations

import json
import os
import re
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from pydantic import BaseModel, Field, field_validator

from core.llm_config import get_extractor_llm
from core.transcript_utils import plain_transcript_capped


EXTRACTOR_CHAR_CAP = int(os.getenv("EXTRACTOR_CHAR_CAP", "24000"))


# Pydantic schemas

class ActionItem(BaseModel):
    task: str = Field(description="Task description")
    owner: str = Field(default="Unknown")
    deadline: str = Field(default="Not specified")
    source_timestamp: str = Field(default="unknown")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            return max(0.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            return 1.0


class KeyDecision(BaseModel):
    decision: str
    rationale: str = Field(default="Not stated")
    source_timestamp: str = Field(default="unknown")


class OpenQuestion(BaseModel):
    question: str
    context: str = Field(default="")
    source_timestamp: str = Field(default="unknown")


class MeetingExtractions(BaseModel):
    action_items: List[ActionItem] = Field(default_factory=list)
    key_decisions: List[KeyDecision] = Field(default_factory=list)
    open_questions: List[OpenQuestion] = Field(default_factory=list)


# Shared helpers

def _build_chain(system_prompt: str):
    llm = get_extractor_llm()
    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )


def _extract_json(raw: str) -> dict | list:
    """Parse JSON from a model response, including fenced or extra text."""
    # Strip all markdown code fence variants
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()

    # Try to find a balanced JSON object first, then array
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = cleaned.find(open_ch)
        if start == -1:
            continue
        # Walk forward counting depth to find the matching close
        depth = 0
        end = -1
        in_string = False
        escape_next = False
        for i, ch in enumerate(cleaned[start:], start):
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end != -1:
            candidate = cleaned[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    raise ValueError(f"No valid JSON found in LLM response:\n{raw[:400]}")


def _prepare(transcript: str) -> str:
    """Cap plain transcript text for a single extractor LLM call."""
    return plain_transcript_capped(transcript, char_limit=EXTRACTOR_CHAR_CAP)


def _invoke(prompt_str: str, transcript: str) -> str:
    """Call the LLM and log the raw response for debugging."""
    raw = _build_chain(prompt_str).invoke(transcript)
    print(f"[extractor] raw response ({len(raw)} chars): {raw[:300]}")
    return raw


# Action items

_ACTION_PROMPT = """\
You are a meeting analyst. Extract all action items from the transcript below.

Rules:
- Only extract tasks explicitly stated. Never invent owners or deadlines.
- source_timestamp: use the nearest timestamp label if present, else "unknown".
- confidence: 0.0 to 1.0, how clearly this is an assigned task.

Respond with ONLY a JSON object. No explanation, no markdown:
{{"action_items": [{{"task": "string", "owner": "string", "deadline": "string", "source_timestamp": "string", "confidence": 0.9}}]}}

If none exist: {{"action_items": []}}

Transcript:
"""


def extract_action_items(transcript: str) -> List[ActionItem]:
    text = _prepare(transcript)
    raw = _invoke(_ACTION_PROMPT, text)
    try:
        data = _extract_json(raw)
        items = data.get("action_items", []) if isinstance(data, dict) else data
        result = [ActionItem(**i) for i in items if i.get("task", "").strip()]
        return result if result else []
    except Exception as exc:
        print(f"[extractor] action_items failed: {exc}")
        return []


# Key decisions

_DECISION_PROMPT = """\
You are a meeting analyst. Extract all key decisions from the transcript below.

Rules:
- Only decisions explicitly made or confirmed.
- source_timestamp: use the nearest timestamp label if present, else "unknown".

Respond with ONLY a JSON object. No explanation, no markdown:
{{"key_decisions": [{{"decision": "string", "rationale": "string", "source_timestamp": "string"}}]}}

If none exist: {{"key_decisions": []}}

Transcript:
"""


def extract_key_decisions(transcript: str) -> List[KeyDecision]:
    text = _prepare(transcript)
    raw = _invoke(_DECISION_PROMPT, text)
    try:
        data = _extract_json(raw)
        items = data.get("key_decisions", []) if isinstance(data, dict) else data
        result = [KeyDecision(**i) for i in items if i.get("decision", "").strip()]
        return result if result else []
    except Exception as exc:
        print(f"[extractor] key_decisions failed: {exc}")
        return []


# Open questions

_QUESTION_PROMPT = """\
You are a meeting analyst. Extract all unresolved questions from the transcript below.

Rules:
- Only questions NOT answered within the transcript.
- source_timestamp: use the nearest timestamp label if present, else "unknown".

Respond with ONLY a JSON object. No explanation, no markdown:
{{"open_questions": [{{"question": "string", "context": "string", "source_timestamp": "string"}}]}}

If none exist: {{"open_questions": []}}

Transcript:
"""


def extract_questions(transcript: str) -> List[OpenQuestion]:
    text = _prepare(transcript)
    raw = _invoke(_QUESTION_PROMPT, text)
    try:
        data = _extract_json(raw)
        items = data.get("open_questions", []) if isinstance(data, dict) else data
        result = [OpenQuestion(**i) for i in items if i.get("question", "").strip()]
        return result if result else []
    except Exception as exc:
        print(f"[extractor] open_questions failed: {exc}")
        return []


# Convenience wrapper

def extract_all(transcript: str) -> MeetingExtractions:
    return MeetingExtractions(
        action_items=extract_action_items(transcript),
        key_decisions=extract_key_decisions(transcript),
        open_questions=extract_questions(transcript),
    )
