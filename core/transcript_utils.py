"""Shorten timestamped transcripts before sending them to language models."""

from __future__ import annotations

import re
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from core.transcriber import TranscriptSegment


def compress_timestamped_transcript(
    timestamped_text: str,
    char_limit: int = 20_000,
) -> str:
    """Shorten timestamps, merge lines, and limit transcript length."""
    lines = timestamped_text.strip().splitlines()

    parsed = []
    pattern = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.\d+\]\s*(.*)")
    for line in lines:
        m = pattern.match(line.strip())
        if m:
            h, mi, s, text = m.groups()
            total_min = int(h) * 60 + int(mi)
            ts = f"{total_min:02d}:{s}"
            parsed.append((ts, text.strip()))
        elif line.strip():
            # Keep continuation lines with the previous timestamp.
            if parsed:
                prev_ts, prev_txt = parsed[-1]
                parsed[-1] = (prev_ts, prev_txt + " " + line.strip())
            else:
                parsed.append(("00:00", line.strip()))

    if not parsed:
        # If timestamps are missing, cap the original text.
        return timestamped_text[:char_limit]

    # Keep one timestamp for the merged transcript.
    merged: List[tuple] = []
    for ts, text in parsed:
        if merged:
            merged[-1] = (merged[-1][0], merged[-1][1] + " " + text)
        else:
            merged.append((ts, text))

    result_lines = [f"[{ts}] {text}" for ts, text in merged]
    result = "\n".join(result_lines)

    if len(result) > char_limit:
        result = result[:char_limit]
        # Avoid cutting off the last word when possible.
        last_newline = result.rfind("\n")
        if last_newline > char_limit * 0.8:
            result = result[:last_newline]
        result += "\n[... transcript truncated for length ...]"

    return result


def plain_transcript_capped(transcript: str, char_limit: int = 20_000) -> str:
    """Limit plain transcript text to the requested character count."""
    if len(transcript) <= char_limit:
        return transcript
    truncated = transcript[:char_limit]
    last_space = truncated.rfind(" ")
    if last_space > char_limit * 0.9:
        truncated = truncated[:last_space]
    return truncated + " [... truncated ...]"
