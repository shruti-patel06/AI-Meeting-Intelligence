"""Summarize meeting transcripts by topic and generate a short title."""

from __future__ import annotations

import os
import re
from typing import List, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.llm_config import get_summarizer_llm, get_title_llm, LLM_INPUT_CHAR_CAP
from core.transcript_utils import compress_timestamped_transcript


# Text splitting

# Leave room for instructions and the model's response.
_CHUNK_SIZE    = int(os.getenv("SUMMARIZER_CHUNK_SIZE",    "6000"))
_CHUNK_OVERLAP = int(os.getenv("SUMMARIZER_CHUNK_OVERLAP", "200"))


def _split(text: str, size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP) -> List[str]:
    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
    ).split_text(text)


# Find discussion topics.

_SEGMENT_PROMPT = """\
You are an expert at analysing meeting transcripts.

Identify the distinct topics discussed in the excerpt below.
For each topic give a short title (≤ 6 words) and copy the relevant passage.

Reply in this exact repeating format:

TOPIC: <title>
CONTENT:
<passage>
---

If there are no distinct topics, use:
TOPIC: General Discussion
CONTENT:
<full text>
---
"""


def segment_into_topics(transcript: str) -> List[Tuple[str, str]]:
    """Split transcript into (title, text) topic pairs."""
    llm = get_summarizer_llm()
    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", _SEGMENT_PROMPT),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )

    chunks = _split(transcript)
    topics: List[Tuple[str, str]] = []
    seen: set = set()

    for chunk in chunks:
        raw = chain.invoke(chunk)
        for block in raw.split("---"):
            block = block.strip()
            if not block:
                continue
            tm = re.search(r"TOPIC:\s*(.+)", block)
            cm = re.search(r"CONTENT:\s*([\s\S]+)", block)
            if not tm or not cm:
                continue
            title   = tm.group(1).strip()
            content = cm.group(1).strip()
            if title in seen:
                for i, (t, c) in enumerate(topics):
                    if t == title:
                        topics[i] = (t, c + "\n" + content)
                        break
            else:
                topics.append((title, content))
                seen.add(title)

    return topics or [("General Discussion", transcript)]


# Summarize each topic.

_TOPIC_SUMMARY_PROMPT = """\
Summarize the following section of a meeting transcript.
Topic: {topic}

Be concise (3-6 bullet points). Preserve timestamps ([MM:SS]).

Transcript:
{text}
"""


def _summarize_topic(title: str, text: str) -> str:
    llm = get_summarizer_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert meeting summarizer. Be concise."),
        ("human", _TOPIC_SUMMARY_PROMPT),
    ])
    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"topic": title, "text": x})
        | prompt
        | llm
        | StrOutputParser()
    )
    # Summarize long topics in smaller pieces first.
    if len(text) > _CHUNK_SIZE:
        sub_summaries = [chain.invoke(c) for c in _split(text)]
        text = "\n\n".join(sub_summaries)
    return chain.invoke(text)


# Combine topic summaries into meeting minutes.

_MINUTES_PROMPT = """\
Combine the per-topic summaries below into structured meeting minutes:

## Meeting Overview
<2–3 sentence overview>

## Topics Discussed
<### Topic Title + bullet points for each topic>

## Key Takeaways
<3–5 most important points>

## Action Items Preview
<Explicit tasks and owners. Mark duplicates "(duplicate)".>

Preserve any [MM:SS] timestamps from the summaries.

Topic summaries:
{summaries}
"""


def _build_minutes(topic_summaries: List[Tuple[str, str]]) -> str:
    combined = "\n\n".join(f"### {t}\n{s}" for t, s in topic_summaries)
    if len(combined) > LLM_INPUT_CHAR_CAP:
        # Keep all sections, even when minutes need multiple requests.
        parts = _split(combined, size=LLM_INPUT_CHAR_CAP, overlap=0)
        return "\n\n".join(_minutes_for_part(part) for part in parts)
    return _minutes_for_part(combined)


def _minutes_for_part(combined: str) -> str:
    llm = get_summarizer_llm()
    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"summaries": x})
        | ChatPromptTemplate.from_messages([
            ("system", "You produce clear, structured meeting minutes."),
            ("human", _MINUTES_PROMPT),
        ])
        | llm
        | StrOutputParser()
    )
    return chain.invoke(combined)


# Public functions

def summarize(transcript: str) -> str:
    """Create structured meeting minutes from a transcript."""
    compressed = compress_timestamped_transcript(transcript)

    print("[summarizer] Segmenting into topics…")
    topics = segment_into_topics(compressed)
    print(f"[summarizer] {len(topics)} topic(s) found.")

    summaries: List[Tuple[str, str]] = []
    for i, (title, text) in enumerate(topics):
        print(f"[summarizer] Summarizing {i+1}/{len(topics)}: '{title}'")
        summaries.append((title, _summarize_topic(title, text)))

    print("[summarizer] Building meeting minutes…")
    return _build_minutes(summaries)


def generate_title(transcript: str) -> str:
    """Generate a title from the beginning of the transcript."""
    llm = get_title_llm()
    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            (
                "system",
                "Generate a short professional meeting title (max 8 words). "
                "Return only the title, nothing else.",
            ),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )
    # A short excerpt is enough to generate a title.
    return chain.invoke(transcript[:1500])
