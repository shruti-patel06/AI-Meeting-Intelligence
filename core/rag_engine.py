"""Answer meeting questions using transcript search and timestamps."""

from __future__ import annotations

from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.vector_store import build_vector_store, load_vector_store, get_retriever
from core.llm_config import get_rag_llm


# Format retrieved transcript chunks.

def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _youtube_link(video_url: Optional[str], start_sec: float) -> str | None:
    """Build a YouTube deep-link that begins at *start_sec* seconds."""
    if not video_url:
        return None
    if "youtube.com/watch" in video_url or "youtu.be/" in video_url:
        t = int(start_sec)
        sep = "&" if "?" in video_url else "?"
        return f"{video_url}{sep}t={t}s"
    return None


def format_docs_with_metadata(
    docs: List[Document],
    video_url: Optional[str] = None,
) -> str:
    """Add timestamps and optional video links to retrieved chunks."""
    parts: List[str] = []
    for doc in docs:
        meta = doc.metadata
        ts = meta.get("timestamp_str", "unknown")
        start = meta.get("start", 0.0)

        header = f"[{ts}]"
        link = _youtube_link(video_url, start)
        link_str = f" — {link}" if link else ""
        parts.append(f"{header}{link_str}:\n{doc.page_content}")

    return "\n\n".join(parts)


# Build the question-answering chain.

_SYSTEM_PROMPT = """\
You are an expert meeting assistant.

For greetings, thanks, and casual conversation, respond naturally without
needing transcript evidence.

For all other questions, answer ONLY from the meeting transcript context
provided below.  If the answer is not in the context, say:
"I could not find this information in the meeting transcript."

Each context chunk is prefixed with its timestamp, e.g.:
  [00:12:34] ...

When your answer is based on a specific passage, cite the timestamp.
If a YouTube link is included in the context, include it in your answer so
the user can jump to that moment in the video.

Always be concise and precise.

Context from meeting transcript:
{context}
"""


def build_rag_chain(
    transcript_or_segments,
    meeting_id: str,
    video_url: Optional[str] = None,
):
    """Create a question-answering chain for one meeting."""
    vector_store = build_vector_store(transcript_or_segments, meeting_id)
    retriever = get_retriever(vector_store, k=5)

    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    def _format(docs):
        return format_docs_with_metadata(docs, video_url=video_url)

    rag_chain = (
        {
            "context": retriever | RunnableLambda(_format),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_rag_llm()
        | StrOutputParser()
    )

    return rag_chain


def load_rag_chain(
    meeting_id: str,
    video_url: Optional[str] = None,
):
    """Load a meeting's saved search index and create its answer chain."""
    vector_store = load_vector_store(meeting_id)
    retriever = get_retriever(vector_store, k=5)

    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    def _format(docs):
        return format_docs_with_metadata(docs, video_url=video_url)

    rag_chain = (
        {
            "context": retriever | RunnableLambda(_format),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_rag_llm()
        | StrOutputParser()
    )

    return rag_chain


def ask_question(rag_chain, question: str) -> str:
    print(f"[rag] Q: {question}")
    answer = rag_chain.invoke(question)
    print(f"[rag] A: {answer[:200]}")
    return answer
