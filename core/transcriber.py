"""Transcribe audio with Whisper or Sarvam and return timestamped segments."""

from __future__ import annotations

import os
import time
import hashlib
import json
import tempfile
from dataclasses import dataclass
from typing import List

import requests
from pydub import AudioSegment

# Configuration

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
WHISPER_NO_SPEECH_THRESHOLD = float(os.getenv("WHISPER_NO_SPEECH_THRESHOLD", "0.6"))

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v3")


# Data model

@dataclass
class TranscriptSegment:
    text: str
    start: float          # seconds from start of original recording
    end: float
    chunk_index: int = 0
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "chunk_index": self.chunk_index,
            "confidence": self.confidence,
        }

    @property
    def timestamp_str(self) -> str:
        return _fmt_time(self.start)


def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def segments_to_text(segments: List[TranscriptSegment]) -> str:
    return " ".join(s.text.strip() for s in segments if s.text.strip())


def segments_to_timestamped_text(segments: List[TranscriptSegment]) -> str:
    return "\n".join(
        f"[{s.timestamp_str}] {s.text.strip()}"
        for s in segments
        if s.text.strip()
    )


# Whisper

_whisper_model = None


def _load_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        print(f"[transcriber] Loading Whisper '{WHISPER_MODEL}'…")
        t0 = time.time()
        _whisper_model = whisper.load_model(WHISPER_MODEL)
        print(f"[transcriber] Whisper ready ({time.time() - t0:.1f}s).")
    return _whisper_model


def transcribe_whisper(wav_path: str) -> List[TranscriptSegment]:
    """Transcribe a WAV and return timestamped segments."""
    import torch
    model = _load_whisper()

    use_fp16 = torch.cuda.is_available()

    print(f"[transcriber] Whisper transcribing '{os.path.basename(wav_path)}'…")
    t0 = time.time()

    result = model.transcribe(
        wav_path,
        task="transcribe",
        word_timestamps=False,
        verbose=False,
        beam_size=WHISPER_BEAM_SIZE,
        fp16=use_fp16,
    )

    elapsed = time.time() - t0
    print(f"[transcriber] Whisper done in {elapsed:.1f}s.")

    segments: List[TranscriptSegment] = []

    for seg in result.get("segments", []):
        no_speech = seg.get("no_speech_prob", 0.0)
        if no_speech > WHISPER_NO_SPEECH_THRESHOLD:
            continue
        segments.append(TranscriptSegment(
            text=seg["text"],
            start=round(seg["start"], 3),
            end=round(seg["end"], 3),
            chunk_index=0,
            confidence=round(1.0 - no_speech, 4),
        ))

    # Fallback: Whisper produced text but no segment list
    if not segments and result.get("text", "").strip():
        from pydub import AudioSegment as PydubSeg
        duration = len(PydubSeg.from_wav(wav_path)) / 1000.0
        segments.append(TranscriptSegment(
            text=result["text"],
            start=0.0,
            end=round(duration, 3),
            chunk_index=0,
        ))

    return segments


# Sarvam

def _send_to_sarvam(piece_path: str) -> str:
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in .env")
    headers = {"api-subscription-key": SARVAM_API_KEY}
    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )
    if not response.ok:
        print(f"[sarvam] HTTP {response.status_code}: {response.text}")
        response.raise_for_status()
    return response.json().get("transcript", "")


def transcribe_sarvam_chunks(chunks: list) -> List[TranscriptSegment]:
    """Transcribe Sarvam slices and return timestamped segments."""
    segments: List[TranscriptSegment] = []
    total = len(chunks)

    for chunk in chunks:
        path = chunk["path"]
        start = chunk["start_sec"]
        end = chunk["end_sec"]
        idx = chunk["index"]

        print(f"  → Sarvam slice {idx + 1}/{total} [{_fmt_time(start)}]…")
        try:
            text = _send_to_sarvam(path)
            if text.strip():
                segments.append(TranscriptSegment(
                    text=text,
                    start=round(start, 3),
                    end=round(end, 3),
                    chunk_index=idx,
                ))
        except Exception as exc:
            print(f"  [sarvam] Slice {idx} failed: {exc} — skipping.")

    return segments


# Transcription entry point

def transcribe_all(
    chunks: list,
    language: str = "english",
    progress_callback=None,
) -> List[TranscriptSegment]:
    """Transcribe prepared audio chunks and return timestamped segments."""
    # Support callers that pass file paths instead of descriptors.
    normalised: List[dict] = []
    for i, item in enumerate(chunks):
        if isinstance(item, str):
            normalised.append({
                "path": item, "index": i,
                "start_sec": 0.0, "end_sec": 0.0,
                "source_path": item, "mode": "full",
            })
        else:
            normalised.append(item)

    is_sarvam = language.lower() == "hinglish"
    engine = "Sarvam AI" if is_sarvam else "Whisper"
    print(f"[transcriber] Engine: {engine} | {len(normalised)} chunk(s).")

    if is_sarvam:
        all_segments = transcribe_sarvam_chunks(normalised)
    else:
        # Whisper processes the complete WAV in one call.
        wav_path = normalised[0]["path"]
        if progress_callback:
            progress_callback("Checking for a saved transcript…")
        cache_path = _transcript_cache_path(wav_path)
        try:
            with open(cache_path, encoding="utf-8") as handle:
                saved = json.load(handle)
            cached = [TranscriptSegment(**item) for item in saved]
            if cached and all(
                isinstance(item.text, str) and item.start >= 0 and item.end >= item.start
                for item in cached
            ):
                if progress_callback:
                    progress_callback("Reusing the saved transcript for this audio and Whisper configuration.")
                return cached
        except (OSError, ValueError, TypeError, KeyError):
            pass
        if progress_callback:
            progress_callback(f"Transcribing with Whisper '{WHISPER_MODEL}' (first use may load/download the model)…")
        all_segments = transcribe_whisper(wav_path)
        if all_segments:
            temp_path = None
            try:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=os.path.dirname(cache_path),
                    suffix=".tmp", delete=False,
                ) as handle:
                    temp_path = handle.name
                    json.dump([item.to_dict() for item in all_segments], handle)
                os.replace(temp_path, cache_path)
            except OSError as exc:
                print(f"[transcriber] Could not save transcript cache: {exc}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    print(f"[transcriber] Done — {len(all_segments)} segment(s).")
    return all_segments


def _transcript_cache_path(wav_path: str) -> str:
    """Key by complete audio content and transcription settings, not filename."""
    from importlib.metadata import version
    settings = ("transcript-v1", version("openai-whisper"), WHISPER_MODEL,
                WHISPER_BEAM_SIZE, WHISPER_NO_SPEECH_THRESHOLD)
    digest = hashlib.sha256(repr(settings).encode())
    with open(wav_path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "downloades", ".cache", "transcripts", digest.hexdigest() + ".json")
