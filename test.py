"""Run the pipeline on a sample recording."""

from dotenv import load_dotenv
load_dotenv()

from utils.audio_processor import process_input, cleanup_chunks
from core.transcriber import transcribe_all, segments_to_text, segments_to_timestamped_text
from core.summarizer import generate_title, summarize
from core.extractor import extract_action_items, extract_key_decisions, extract_questions

# Sample input
source   = "sample_video_or_audio_url"
language = "english"   # "english" → Whisper  |  "hinglish" → Sarvam

# Set language to "hinglish" to test Sarvam instead.

# Prepare audio.
chunks = process_input(source, language=language)

# Transcribe.
segments = transcribe_all(chunks, language=language)
cleanup_chunks(chunks)

transcript          = segments_to_text(segments)
timestamped_transcript = segments_to_timestamped_text(segments)

print("\n" + "=" * 60)
print("TRANSCRIPT (first 500 chars)")
print("=" * 60)
print(transcript[:500] + ("..." if len(transcript) > 500 else ""))

# Generate the title and summary.
title   = generate_title(timestamped_transcript)
summary = summarize(timestamped_transcript)

print("\n" + "=" * 60)
print(f"TITLE: {title}")
print("=" * 60)
print("\nSUMMARY")
print("-" * 60)
print(summary)

# Extract meeting details.
action_items = extract_action_items(timestamped_transcript)
decisions    = extract_key_decisions(timestamped_transcript)
questions    = extract_questions(timestamped_transcript)

print("\n" + "=" * 60)
print("ACTION ITEMS")
print("=" * 60)
for item in action_items:
    owner    = f" — {item.owner}"    if item.owner    != "Unknown"       else ""
    deadline = f" (by {item.deadline})" if item.deadline != "Not specified" else ""
    ts       = f" [{item.source_timestamp}]" if item.source_timestamp != "unknown" else ""
    print(f"  • {item.task}{owner}{deadline}{ts}  [{item.confidence:.0%}]")

print("\n" + "=" * 60)
print("KEY DECISIONS")
print("=" * 60)
for dec in decisions:
    ts = f" [{dec.source_timestamp}]" if dec.source_timestamp != "unknown" else ""
    print(f"  • {dec.decision}{ts}")

print("\n" + "=" * 60)
print("OPEN QUESTIONS")
print("=" * 60)
for q in questions:
    ts = f" [{q.source_timestamp}]" if q.source_timestamp != "unknown" else ""
    print(f"  • {q.question}{ts}")
