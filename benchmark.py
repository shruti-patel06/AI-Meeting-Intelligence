"""Run benchmarks for transcription, extraction, and retrieval."""

from __future__ import annotations

import json
import math
import re
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

# Benchmark settings

AUDIO_FILE = r"downloades\The problem with pausing AI development.wav"   # ← change to your file

# Set a reference transcript to measure WER; leave None to skip.
REFERENCE_TRANSCRIPT: Optional[str] = None

# Questions and expected keywords for the retrieval benchmark.
RAG_TEST_QUESTIONS: List[Tuple[str, List[str]]] = [
    ("What action items were discussed?",  ["action", "task", "follow"]),
    ("What decisions were made?",          ["decided", "agreed", "will"]),
    ("What questions were raised?",        ["question", "unclear", "need"]),
]

# Load app modules after environment variables.

from utils.audio_processor import process_input, cleanup_chunks, _wav_duration_sec
from core.transcriber import (
    transcribe_all,
    segments_to_text,
    segments_to_timestamped_text,
)
from core.transcript_utils import compress_timestamped_transcript, plain_transcript_capped
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.summarizer import summarize, generate_title
from core.vector_store import build_vector_store, get_retriever, _drop_collection, _collection_name
from core.rag_engine import build_rag_chain, ask_question
from core.metrics import (
    evaluate_transcription,
    evaluate_retrieval,
    ProcessingTimer,
    compute_processing_rate,
)


# Helpers

def _audio_duration(source: str) -> float:
    """Return duration in seconds for a local file."""
    try:
        duration = float(_wav_duration_sec(source))
        if math.isfinite(duration) and duration > 0:
            return duration
    except (ImportError, OSError, EOFError, RuntimeError, ValueError):
        pass
    try:
        from moviepy.editor import VideoFileClip
        with VideoFileClip(source) as clip:
            duration = float(clip.duration)
            if math.isfinite(duration) and duration > 0:
                return duration
    except (ImportError, OSError, EOFError, RuntimeError, ValueError):
        pass
    try:
        import wave
        with wave.open(source, "rb") as w:
            duration = w.getnframes() / float(w.getframerate())
            return duration if math.isfinite(duration) and duration > 0 else 0.0
    except (EOFError, ImportError, OSError, ValueError):
        return 0.0


def bench_transcription_wer(
    segments,
    reference: str,
) -> Dict:
    """WER / CER against a manually verified reference transcript."""
    hypothesis = segments_to_text(segments)
    scores = evaluate_transcription(reference.strip(), hypothesis)
    result = {
        "wer_percent":      round(scores["wer"] * 100, 2),
        "cer_percent":      round(scores["cer"] * 100, 2),
        "accuracy_percent": round((1 - scores["wer"]) * 100, 2),
        "reference_words":  len(reference.split()),
        "hypothesis_words": len(hypothesis.split()),
    }
    print(f"  WER:      {result['wer_percent']}%")
    print(f"  CER:      {result['cer_percent']}%")
    print(f"  Accuracy: {result['accuracy_percent']}%")
    return result


def bench_processing_speed(
    audio_file: str,
) -> Tuple[Dict, list]:
    """Time the pipeline and return its results with transcript segments."""
    timings: Dict[str, float] = {}
    meeting_id = f"bench_{int(time.time())}"

    # 1. Audio processing
    with ProcessingTimer("audio") as t:
        chunks = process_input(audio_file, language="English")
    timings["audio_processing"] = t.elapsed
    source_wav = chunks[0].get("source_path", "")

    # Audio duration
    audio_dur = _wav_duration_sec(source_wav) if os.path.exists(source_wav) else _audio_duration(audio_file)
    if audio_dur == 0.0:
        audio_dur = _audio_duration(audio_file)

    # 2. Transcription
    with ProcessingTimer("transcription") as t:
        segments = transcribe_all(
            chunks,
            language="English",
        )
    timings["transcription"] = t.elapsed
    cleanup_chunks(chunks)

    transcript      = segments_to_text(segments)
    timestamped_transcript = segments_to_timestamped_text(segments)

    # 3. Title generation
    with ProcessingTimer("title") as t:
        _ = generate_title(timestamped_transcript)
    timings["title"] = t.elapsed

    # 4. Summarization
    with ProcessingTimer("summarization") as t:
        _ = summarize(timestamped_transcript)
    timings["summarization"] = t.elapsed

    # 5. All extractors
    with ProcessingTimer("extraction") as t:
        _ = extract_action_items(transcript)
        _ = extract_key_decisions(transcript)
        _ = extract_questions(transcript)
    timings["extraction"] = t.elapsed

    # 6. Vector store
    with ProcessingTimer("vector_index") as t:
        vs = build_vector_store(segments, meeting_id=meeting_id)
    timings["vector_index"] = t.elapsed

    # Cleanup vector store
    _drop_collection(_collection_name(meeting_id))

    total = sum(timings.values())
    rate  = compute_processing_rate(audio_dur, total)

    result = {
        "audio_duration_seconds":   round(audio_dur, 2),
        "audio_duration_minutes":   round(audio_dur / 60, 2),
        "total_processing_seconds": round(total, 2),
        "sec_per_audio_minute":     rate["sec_per_audio_min"],
        "realtime_factor":          round(audio_dur / total, 2) if total > 0 else 0,
        "stage_breakdown":          {k: round(v, 2) for k, v in timings.items()},
    }

    print(f"  Audio duration:    {result['audio_duration_minutes']} min")
    print(f"  Total processing:  {result['total_processing_seconds']}s")
    print(f"  Realtime factor:   {result['realtime_factor']}x  "
          f"({result['sec_per_audio_minute']}s per audio minute)")
    print("  Stage breakdown:")
    for stage, secs in result["stage_breakdown"].items():
        pct = (secs / total * 100) if total else 0
        print(f"    {stage:<20} {secs:6.2f}s  ({pct:.1f}%)")

    return result, segments


def bench_token_compression(segments) -> Dict:
    """Measure token reduction from timestamped transcript compression."""
    timestamped = segments_to_timestamped_text(segments)
    compressed = compress_timestamped_transcript(timestamped)

    import tiktoken
    encoding = tiktoken.get_encoding("o200k_harmony")
    spoken = re.sub(r"(?m)^\[\d{2,}:\d{2}:\d{2}\.\d+\] ", "", timestamped)
    retained = re.sub(r"(?m)^\[\d{2,}:\d{2}\] ", "", compressed)
    if spoken.split() != retained.split():
        raise ValueError("Transcript content changed during compression")
    orig_tokens = len(encoding.encode_ordinary(timestamped))
    comp_tokens = len(encoding.encode_ordinary(compressed))
    reduction   = orig_tokens - comp_tokens
    ratio       = comp_tokens / orig_tokens if orig_tokens else 1

    result = {
        "encoding": encoding.name,
        "content_verified": True,
        "timestamp_count": len(compressed.splitlines()),
        "original_chars":        len(timestamped),
        "compressed_chars":      len(compressed),
        "original_tokens":   orig_tokens,
        "compressed_tokens": comp_tokens,
        "token_reduction":       reduction,
        "reduction_percent":     round((1 - ratio) * 100, 2),
        "compression_ratio":     round(ratio, 3),
    }

    print(f"  Original tokens:   {orig_tokens:,}")
    print(f"  Timestamp-aware tokens: {comp_tokens:,}")
    print(f"  Reduction: {result['reduction_percent']}%")
    return result


def bench_extraction(segments) -> Dict:
    """Count extracted action items, decisions, questions."""
    transcript = segments_to_text(segments)

    with ProcessingTimer("actions") as t:
        actions = extract_action_items(transcript)
    with ProcessingTimer("decisions") as t2:
        decisions = extract_key_decisions(transcript)
    with ProcessingTimer("questions") as t3:
        questions = extract_questions(transcript)

    result = {
        "action_items_found": len(actions),
        "decisions_found":    len(decisions),
        "questions_found":    len(questions),
        "total_items":        len(actions) + len(decisions) + len(questions),
        "sample_actions":     [a.task for a in actions[:3]],
        "sample_decisions":   [d.decision for d in decisions[:3]],
        "sample_questions":   [q.question for q in questions[:3]],
    }

    print(f"  Action items: {result['action_items_found']}")
    print(f"  Decisions:    {result['decisions_found']}")
    print(f"  Questions:    {result['questions_found']}")
    return result


def bench_rag_retrieval(
    segments,
    test_questions: List[Tuple[str, List[str]]],
) -> Dict:
    """Test RAG retrieval quality with known question/keyword pairs."""
    meeting_id = f"bench_rag_{int(time.time())}"
    vs = build_vector_store(segments, meeting_id=meeting_id)
    video_url = None
    rag_chain = build_rag_chain(segments, meeting_id=meeting_id, video_url=video_url)

    recall_scores = []
    per_question  = []

    for question, keywords in test_questions:
        answer = ask_question(rag_chain, question)
        answer_lower = answer.lower()
        found = [kw for kw in keywords if kw.lower() in answer_lower]
        recall = len(found) / len(keywords) if keywords else 0.0
        recall_scores.append(recall)
        per_question.append({
            "question":       question,
            "keywords_found": found,
            "recall":         round(recall, 3),
        })
        print(f"  Q: {question[:55]}...")
        print(f"     Recall: {recall:.0%}  (found: {found})")

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0

    # Cleanup
    _drop_collection(_collection_name(meeting_id))

    result = {
        "num_questions":      len(test_questions),
        "avg_recall_percent": round(avg_recall * 100, 2),
        "per_question":       per_question,
    }

    print(f"  Average Recall@keywords: {result['avg_recall_percent']}%")
    return result


# Resume bullet generator

def print_resume_bullets(results: Dict) -> None:
    print("\n" + "=" * 65)
    print("RESUME BULLETS  (ATS-optimised, copy-paste ready)")
    print("=" * 65 + "\n")

    speed  = results.get("processing_speed", {})
    comp   = results.get("token_compression", {})
    wer    = results.get("transcription_wer", {})
    rag    = results.get("rag_retrieval", {})
    ext    = results.get("extraction", {})

    # Bullet 1 — transcription + speed
    if speed:
        rt = speed.get("realtime_factor", "?")
        spm = speed.get("sec_per_audio_minute", "?")
        wer_str = (f", achieving {wer['accuracy_percent']}% transcription accuracy (WER {wer['wer_percent']}%)"
                   if wer else "")
        print(f"• Built end-to-end meeting intelligence pipeline with Whisper (small) "
              f"single-pass transcription{wer_str}; processes audio at {rt}× realtime "
              f"({spm}s per audio minute) on CPU.\n")

    # Bullet 2 — token compression
    if comp:
        print(f"Transcript tokens ({comp['encoding']}): {comp['original_tokens']:,} original, "
              f"{comp['compressed_tokens']:,} with periodic timestamps.")

    # Bullet 3 — RAG retrieval
    if rag:
        print(f"• Implemented timestamp-aware semantic search over meeting transcripts "
              f"using ChromaDB + sentence-transformers; achieved {rag['avg_recall_percent']}% "
              f"keyword recall on {rag['num_questions']} natural-language queries with "
              f"deep-link citations to exact video moments.\n")

    # Bullet 4 — structured extraction
    if ext:
        print(f"• Designed LLM extraction pipeline (Groq openai/gpt-oss-20b) with "
              f"depth-aware JSON parser to surface {ext['action_items_found']} action items, "
              f"{ext['decisions_found']} decisions, and {ext['questions_found']} open questions "
              f"per meeting from up to 24,000 characters of transcript.\n")


# Run all benchmarks

def main():
    print("=" * 65)
    print("AI MEETING INTELLIGENCE PLATFORM — BENCHMARK SUITE")
    print("=" * 65)

    if not os.path.exists(AUDIO_FILE):
        print(f"\n❌  File not found: {AUDIO_FILE}")
        print("    Edit AUDIO_FILE in benchmark.py to point at your sample meeting.")
        return

    results: Dict = {"timestamp": datetime.now().isoformat()}

    # 1. Processing speed
    print("\n[1/4] Processing speed benchmark…")
    speed_result, segments = bench_processing_speed(AUDIO_FILE)
    results["processing_speed"] = speed_result

    # 2. Token compression
    print("\n[2/4] Token compression benchmark…")
    results["token_compression"] = bench_token_compression(segments)

    # 3. Extraction counts
    print("\n[3/4] Extraction benchmark…")
    results["extraction"] = bench_extraction(segments)

    # 4. Retrieval
    print("\n[4/4] RAG retrieval benchmark…")
    results["rag_retrieval"] = bench_rag_retrieval(segments, RAG_TEST_QUESTIONS)

    # Optional WER benchmark
    if REFERENCE_TRANSCRIPT:
        print("\n[+]  Transcription accuracy (WER)…")
        results["transcription_wer"] = bench_transcription_wer(segments, REFERENCE_TRANSCRIPT)
    else:
        print("\n[+]  WER skipped — set REFERENCE_TRANSCRIPT in benchmark.py to enable.")

    # Save results
    out_file = "benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n📊  Results saved to {out_file}")

    # Print resume bullets
    print_resume_bullets(results)

    print("\n✅  Done!\n")


if __name__ == "__main__":
    main()
