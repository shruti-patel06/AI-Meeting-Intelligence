"""Shorten timestamped transcripts before sending them to language models."""

from __future__ import annotations

import re
WINDOW_SECONDS = 30
_TIMESTAMP = re.compile(r"^\[(\d{2,}):(\d{2}):(\d{2})\.(\d+)\]\s*")


def compress_timestamped_transcript(timestamped_text: str, window_seconds: int = WINDOW_SECONDS) -> str:
    """Keep the first segment start in each window and all spoken text in order."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    groups = []
    anchor = None
    for line in timestamped_text.splitlines():
        match = _TIMESTAMP.match(line)
        if not match:
            if line.strip():
                groups.append([line])
                anchor = None
            continue
        hours, minutes, seconds, fraction = match.groups()
        start = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
        instant = start + float("0." + fraction)
        if anchor is None or not anchor <= instant < anchor + window_seconds:
            anchor = start
            groups.append([f"[{start // 60:02d}:{start % 60:02d}]"])
        groups[-1].append(line[match.end():])
    return "\n".join(" ".join(group) for group in groups)


def plain_transcript_capped(transcript: str, char_limit: int = 20_000) -> str:
    """Limit plain transcript text to the requested character count."""
    if len(transcript) <= char_limit:
        return transcript
    truncated = transcript[:char_limit]
    last_space = truncated.rfind(" ")
    if last_space > char_limit * 0.9:
        truncated = truncated[:last_space]
    return truncated + " [... truncated ...]"
