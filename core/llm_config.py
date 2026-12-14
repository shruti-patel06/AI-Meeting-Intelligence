# Set up the Groq models used by each part of the app.

from __future__ import annotations

import os
from langchain_groq import ChatGroq


# Override these models in .env if needed.
_SUMMARIZER_MODEL = os.getenv("LLM_SUMMARIZER_MODEL", "openai/gpt-oss-120b")
_EXTRACTOR_MODEL  = os.getenv("LLM_EXTRACTOR_MODEL",  "openai/gpt-oss-20b")
_TITLE_MODEL      = os.getenv("LLM_TITLE_MODEL",       "openai/gpt-oss-20b")
_RAG_MODEL        = os.getenv("LLM_RAG_MODEL",         "openai/gpt-oss-20b")

# Limit prompt size to keep requests within model and rate limits.
LLM_INPUT_CHAR_CAP = int(os.getenv("LLM_INPUT_CHAR_CAP", "20000"))


def get_summarizer_llm(temperature: float = 0.3) -> ChatGroq:
    return ChatGroq(
        model=_SUMMARIZER_MODEL,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
    )


def get_extractor_llm(temperature: float = 0.1) -> ChatGroq:
    return ChatGroq(
        model=_EXTRACTOR_MODEL,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
    )


def get_title_llm() -> ChatGroq:
    return ChatGroq(
        model=_TITLE_MODEL,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3,
    )


def get_rag_llm(temperature: float = 0.7) -> ChatGroq:
    return ChatGroq(
        model=_RAG_MODEL,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
    )
