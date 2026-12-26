"""Run audio processing, transcription, analysis, and meeting search."""

from __future__ import annotations

import time
import uuid


from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input, cleanup_chunks, _wav_duration_sec
from core.transcriber import (
    transcribe_all,
    segments_to_text,
    segments_to_timestamped_text,
)
from core.summarizer import summarize, generate_title
from core.extractor import extract_all
from core.rag_engine import build_rag_chain, ask_question


# Pipeline

def run_pipeline(
    source: str,
    language: str = "English",
    progress_callback=None,
) -> dict:
    """Process a recording and return its transcript, analysis, and search chain."""
    print("\nStarting AI Meeting Intelligence Platform")
    print("=" * 60)

    pipeline_start = time.perf_counter()

    def update(message: str, progress: float):
        print(f"[{int(progress * 100):3d}%] {message}")
        if progress_callback:
            progress_callback(message, progress)

    # Assign a unique ID for this meeting so every component is isolated
    meeting_id = str(uuid.uuid4())
    video_url = source if (source.startswith("http://") or source.startswith("https://")) else None
    print(f"Meeting ID: {meeting_id}")

    # Prepare the audio.
    update("Processing input and downloading audio…", 0.05)
    chunks = process_input(source, language=language,
                           progress_callback=lambda message: update(message, 0.05))
    if not chunks:
        raise ValueError("No audio chunks were generated from the input.")

    # Transcribe the recording.
    update("Transcribing audio…", 0.20)
    segments = transcribe_all(
        chunks,
        language=language,
        progress_callback=lambda message: update(message, 0.20),
    )

    if not segments:
        raise ValueError("Transcription returned no segments.")

    # Remove temporary audio slices.
    cleanup_chunks(chunks)

    # Keep both plain and timestamped transcript forms.
    transcript = segments_to_text(segments)
    timestamped_transcript = segments_to_timestamped_text(segments)

    if not transcript.strip():
        raise ValueError("Transcription produced empty text.")

    print(f"\nTranscript preview (first 300 chars): {transcript[:300]}\n")

    # Generate a title.
    update("Generating meeting title…", 0.35)
    title = generate_title(timestamped_transcript)

    # Summarize the meeting.
    update("Generating structured meeting minutes…", 0.48)
    summary = summarize(timestamped_transcript)

    # Extract all meeting insights together.
    update("Extracting actions, decisions and questions…", 0.62)
    extractions = extract_all(
        timestamped_transcript,
        progress_callback=lambda message: update(message, 0.62),
    )
    action_items = extractions.action_items
    key_decisions = extractions.key_decisions
    open_questions = extractions.open_questions

    # Build the meeting's search index.
    update("Building vector database and initialising RAG…", 0.92)
    rag_chain = build_rag_chain(
        segments,
        meeting_id=meeting_id,
        video_url=video_url,
    )

    # Finish and return results.
    elapsed = round(time.perf_counter() - pipeline_start, 1)
    update(f"Pipeline completed in {elapsed}s!", 1.0)
    print("\nAI Meeting Intelligence Platform — pipeline complete.")
    print("=" * 60)

    return {
        "meeting_id": meeting_id,
        "title": title,
        "transcript": transcript,
        "timestamped_transcript": timestamped_transcript,
        "segments": segments,
        "summary": summary,
        "action_items": action_items,          # List[ActionItem]
        "key_decisions": key_decisions,         # List[KeyDecision]
        "open_questions": open_questions,       # List[OpenQuestion]
        "rag_chain": rag_chain,
        "video_url": video_url,
        "processing_time_sec": elapsed,
        "warnings": extractions.warnings,
    }


# Command-line entry point

if __name__ == "__main__":

    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (English / Hinglish) [English]: ").strip() or "English"
    try:
        result = run_pipeline(
            source=source,
            language=language,
        )

        print("\n" + "=" * 60)
        print(f"📌  Title:          {result['title']}")
        print(f"🆔  Meeting ID:     {result['meeting_id']}")
        print(f"⏱️   Processed in:   {result['processing_time_sec']}s")

        print(f"\n📋  Summary:\n{result['summary']}")
        for warning in result.get("warnings", []):
            print(f"WARNING: {warning}")

        print("\n✅  Action Items:")
        for item in result["action_items"]:
            owner = f" — {item.owner}" if item.owner != "Unknown" else ""
            deadline = f" (by {item.deadline})" if item.deadline != "Not specified" else ""
            ts = f" [{item.source_timestamp}]" if item.source_timestamp != "unknown" else ""
            print(f"  • {item.task}{owner}{deadline}{ts}")

        print("\n🔑  Key Decisions:")
        for dec in result["key_decisions"]:
            ts = f" [{dec.source_timestamp}]" if dec.source_timestamp != "unknown" else ""
            print(f"  • {dec.decision}{ts}")

        print("\n❓  Open Questions:")
        for q in result["open_questions"]:
            ts = f" [{q.source_timestamp}]" if q.source_timestamp != "unknown" else ""
            print(f"  • {q.question}{ts}")

        print("=" * 60)

        # Interactive RAG chat
        print("\n💬  Chat with your meeting (type 'exit' to quit)\n")
        rag_chain = result["rag_chain"]

        while True:
            question = input("You: ").strip()
            if question.lower() in {"exit", "quit", "q"}:
                print("👋  Goodbye!")
                break
            if not question:
                continue
            answer = ask_question(rag_chain, question)
            print(f"\n🤖  Assistant: {answer}\n")

    except Exception as exc:
        print(f"\n❌  Pipeline Error: {exc}")
        raise
