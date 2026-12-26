"""Download, convert, and prepare audio for transcription."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from typing import List, Dict, Any

import yt_dlp
from pydub import AudioSegment


# Audio directories
DOWNLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "downloades")
CACHE_DIR = os.path.join(DOWNLOAD_DIR, ".cache")

os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Keep slices under Sarvam's 30-second limit.
SARVAM_SLICE_SEC = 25


# Cache converted files by their content hash.

def _file_hash(path: str, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for _ in range(4):
            data = fh.read(block)
            if not data:
                break
            h.update(data)
    return h.hexdigest()[:16]


def _cache_meta_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f"{key}.meta.json")


def _write_cache(key: str, wav_path: str) -> None:
    with open(_cache_meta_path(key), "w") as f:
        json.dump({"wav": wav_path, "ts": time.time()}, f)


def _read_cache(key: str) -> str | None:
    meta = _cache_meta_path(key)
    if not os.path.exists(meta):
        return None
    try:
        with open(meta) as f:
            info = json.load(f)
        wav = info.get("wav", "")
        return wav if os.path.exists(wav) else None
    except (json.JSONDecodeError, KeyError):
        return None


# Download

def _retry(fn, attempts: int = 3, delay: float = 2.0):
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                print(f"  [retry {attempt}/{attempts}] {exc} — retrying in {delay}s…")
                time.sleep(delay)
                delay *= 2
    raise last_exc  # type: ignore[misc]


def download_youtube_audio(url: str, progress_callback=None) -> str:
    """Download YouTube audio and return the WAV path."""
    output_template = os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s")
    last_update = 0.0

    def report(message):
        if progress_callback:
            progress_callback(message)

    def download_progress(event):
        nonlocal last_update
        now = time.monotonic()
        if event.get("status") == "downloading" and now - last_update >= 1:
            last_update = now
            downloaded = event.get("downloaded_bytes", 0)
            total = event.get("total_bytes") or event.get("total_bytes_estimate")
            detail = f"{downloaded / 1048576:.1f} MB"
            if total:
                detail += f" / {total / 1048576:.1f} MB ({downloaded / total:.0%})"
            speed = event.get("speed")
            if speed:
                detail += f" at {speed / 1048576:.2f} MB/s"
            report(f"Downloading audio: {detail}")
        elif event.get("status") == "finished":
            report("Download complete. Converting audio to mono 16 kHz WAV…")

    report(f"Preparing audio download. Save folder: {DOWNLOAD_DIR}")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
        "quiet": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "progress_hooks": [download_progress],
        "postprocessor_args": {"ExtractAudio+ffmpeg_o": ["-ac", "1", "-ar", "16000"]},
    }

    def _download():
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
            filename = os.path.splitext(filename)[0] + ".wav"
            if not os.path.isfile(filename) or os.path.getsize(filename) == 0:
                raise RuntimeError(f"Download did not produce the expected WAV: {filename}")
            report(f"Audio saved: {filename}")
            return filename

    return _retry(_download)


# Convert to mono 16 kHz WAV.

def convert_to_wav(input_path: str) -> str:
    """Convert audio or video to a cached mono 16 kHz WAV."""
    key = _file_hash(input_path)
    cached = _read_cache(key)
    if cached:
        print(f"  [cache] Reusing converted WAV: {cached}")
        return cached

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"

    # ffmpeg -i <input> -ac 1 -ar 16000 -y <output>
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ac", "1", "-ar", "16000",
        "-vn",          # drop video stream if present
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        # Fall back to pydub if ffmpeg is not on PATH
        print("  [audio] ffmpeg failed, falling back to pydub…")
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(output_path, format="wav")

    _write_cache(key, output_path)
    return output_path


# Read WAV duration

def _wav_duration_sec(wav_path: str) -> float:
    """Read WAV duration from the header — no audio decode."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            wav_path,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
        return float(out)
    except Exception:
        # pydub fallback
        audio = AudioSegment.from_wav(wav_path)
        return len(audio) / 1000.0


# Slice audio for Sarvam.

def _slice_wav_ffmpeg(src: str, start_sec: float, end_sec: float, dest: str) -> None:
    """Copy the requested audio interval with ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-to", str(end_sec),
        "-i", src,
        "-c", "copy",
        dest,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        # pydub fallback
        audio = AudioSegment.from_wav(src)
        segment = audio[int(start_sec * 1000): int(end_sec * 1000)]
        segment.export(dest, format="wav")


def slice_for_sarvam(wav_path: str) -> List[Dict[str, Any]]:
    """Split a WAV into Sarvam-sized pieces."""
    duration = _wav_duration_sec(wav_path)
    chunks: List[Dict[str, Any]] = []

    for i, start in enumerate(range(0, int(duration), SARVAM_SLICE_SEC)):
        end = min(start + SARVAM_SLICE_SEC, duration)
        slice_path = f"{wav_path}_sarvam_{i}.wav"
        _slice_wav_ffmpeg(wav_path, start, end, slice_path)
        chunks.append({
            "path": slice_path,
            "index": i,
            "start_sec": float(start),
            "end_sec": float(end),
            "source_path": wav_path,
            "mode": "sarvam_slice",
        })

    return chunks


# Cleanup

def cleanup_chunks(chunks: List[Dict[str, Any]]) -> None:
    """Delete temporary slice files. Never deletes the source WAV."""
    for chunk in chunks:
        path = chunk.get("path", "")
        source = chunk.get("source_path", "")
        if path and path != source and os.path.exists(path):
            try:
                os.remove(path)
            except OSError as exc:
                print(f"  [cleanup] Could not remove {path}: {exc}")


def cleanup_converted(wav_path: str) -> None:
    """Delete a _converted.wav file."""
    if wav_path.endswith("_converted.wav") and os.path.exists(wav_path):
        try:
            os.remove(wav_path)
        except OSError as exc:
            print(f"  [cleanup] Could not remove {wav_path}: {exc}")


# Prepare input

def process_input(source: str, language: str = "english", progress_callback=None) -> List[Dict[str, Any]]:
    """Convert input audio and prepare the chunks required by the chosen engine."""
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL — downloading audio…")
        wav_path = download_youtube_audio(source, progress_callback=progress_callback)
    else:
        print("Detected local file — converting to WAV…")
        wav_path = convert_to_wav(source)

    duration = _wav_duration_sec(wav_path)
    print(f"Audio ready — {duration:.1f}s ({duration/60:.1f} min)")

    if language.lower() == "hinglish":
        print("Slicing for Sarvam API…")
        chunks = slice_for_sarvam(wav_path)
        print(f"  {len(chunks)} slice(s) created.")
    else:
        # Whisper handles its own audio windows.
        chunks = [{
            "path": wav_path,
            "index": 0,
            "start_sec": 0.0,
            "end_sec": duration,
            "source_path": wav_path,
            "mode": "full",
        }]
        print("Whisper mode — passing full file (no chunking needed).")

    return chunks
