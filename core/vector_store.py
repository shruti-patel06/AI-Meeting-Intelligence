"""Store transcript chunks separately for each meeting."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, TYPE_CHECKING

import torch
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

if TYPE_CHECKING:
    from core.transcriber import TranscriptSegment


# Settings

CHROMA_DIR = "vector_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Keep chunks small enough for retrieval while retaining their timestamps.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# Cache the embedding model while the app is running.

@lru_cache(maxsize=1)
def _load_embedding(model_name: str, device: str) -> HuggingFaceEmbeddings:
    print(f"[vector_store] Loading embedding model: {model_name} on {device}")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
        show_progress=True,
    )


def get_embedding() -> HuggingFaceEmbeddings:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return _load_embedding(EMBEDDING_MODEL, device)


# Collection names

def _collection_name(meeting_id: str) -> str:
    """Return a Chroma-safe collection name based on the meeting ID."""
    import re
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", meeting_id)
    safe = safe.strip("_-")
    if not safe:
        safe = "meeting"
    return f"mtg_{safe}"[:63]


# Build searchable documents

def _build_documents_from_segments(
    segments: "List[TranscriptSegment]",
    meeting_id: str,
) -> List[Document]:
    """Split transcript segments into searchable chunks with timestamps."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs: List[Document] = []
    global_idx = 0

    for seg in segments:
        if not seg.text.strip():
            continue

        sub_chunks = splitter.split_text(seg.text)
        # Distribute timestamps proportionally across sub-chunks
        seg_duration = max(seg.end - seg.start, 0.0)
        sub_count = len(sub_chunks)

        for j, text in enumerate(sub_chunks):
            frac_start = seg.start + (seg_duration * j / sub_count)
            frac_end = seg.start + (seg_duration * (j + 1) / sub_count)

            docs.append(Document(
                page_content=text,
                metadata={
                    "meeting_id": meeting_id,
                    "chunk_index": global_idx,
                    "start": round(frac_start, 3),
                    "end": round(frac_end, 3),
                    "timestamp_str": _fmt_time(frac_start),
                },
            ))
            global_idx += 1

    return docs


def _build_documents_from_text(
    transcript: str,
    meeting_id: str,
) -> List[Document]:
    """Split plain transcript text into chunks without timestamps."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(transcript)
    return [
        Document(
            page_content=chunk,
            metadata={
                "meeting_id": meeting_id,
                "chunk_index": i,
                "start": 0.0,
                "end": 0.0,
                "timestamp_str": "unknown",
            },
        )
        for i, chunk in enumerate(chunks)
    ]


def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


# Public API

def build_vector_store(
    transcript_or_segments,
    meeting_id: str,
) -> Chroma:
    """Embed a transcript and save it in the meeting's ChromaDB collection."""
    print(f"[vector_store] Building vector store for meeting: {meeting_id}")

    collection = _collection_name(meeting_id)
    embeddings = get_embedding()

    # Replace any previous index for this meeting.
    _drop_collection(collection)

    # Turn the transcript into searchable chunks.
    if isinstance(transcript_or_segments, str):
        docs = _build_documents_from_text(transcript_or_segments, meeting_id)
    else:
        docs = _build_documents_from_segments(transcript_or_segments, meeting_id)

    if not docs:
        raise ValueError("No documents produced from the transcript.")

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection,
        persist_directory=CHROMA_DIR,
    )

    print(f"[vector_store] Indexed {len(docs)} chunk(s) into '{collection}'.")
    return vector_store


def load_vector_store(meeting_id: str) -> Chroma:
    """Open an existing meeting's vector store (read-only)."""
    collection = _collection_name(meeting_id)
    embeddings = get_embedding()
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def get_retriever(vector_store: Chroma, k: int = 5):
    """Return a similarity retriever that also surfaces metadata."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


# Internal helpers

def _drop_collection(collection_name: str) -> None:
    """Delete a ChromaDB collection if it exists."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            client.delete_collection(collection_name)
            print(f"[vector_store] Dropped stale collection '{collection_name}'.")
    except Exception as exc:
        print(f"[vector_store] Could not drop '{collection_name}': {exc}")
