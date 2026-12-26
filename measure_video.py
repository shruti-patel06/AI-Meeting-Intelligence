"""Profile downstream stages on a saved timestamped Whisper transcript."""
import json

import time
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
from groq.resources.chat.completions import Completions
from core.transcriber import TranscriptSegment, _transcript_cache_path, segments_to_timestamped_text
from core.summarizer import generate_title, summarize
from core.extractor import extract_all
from core.rag_engine import build_rag_chain, ask_question
from core.transcript_utils import compress_timestamped_transcript
import tiktoken

def profile(path):
    cache = Path(_transcript_cache_path(str(path)))
    while not cache.exists():
        time.sleep(2)
    segments = [TranscriptSegment(**row) for row in json.loads(cache.read_text())]
    transcript = segments_to_timestamped_text(segments)
    report = {}
    original = Completions.create
    def measured(client, *args, **kwargs):
        response = original(client, *args, **kwargs)
        usage = response.usage
        stats["calls"].append([usage.prompt_tokens, usage.completion_tokens, usage.total_tokens])
        print(name, stats["calls"][-1], response.choices[0].finish_reason)
        return response
    Completions.create = measured
    def index():
        nonlocal chain
        chain = build_rag_chain(segments, meeting_id=path.stem + str(time.time_ns()),
                                video_url="https://www.youtube.com/watch?v="+path.stem)
    chain = None
    try:
        for name, fn in [
            ("title", lambda: generate_title(transcript)),
            ("summary", lambda: summarize(transcript)),
            ("extraction", lambda: extract_all(transcript).model_dump()),
            ("index", index),
            ("chat", lambda: ask_question(chain, "What is the main topic? Cite a timestamp.")),
        ]:
            stats = report[name] = dict(calls=[])
            start = time.perf_counter()
            try:
                stats["result"] = fn()
            except Exception as exc:
                stats["error"] = type(exc).__name__ + " " + str(getattr(exc,"status_code",""))
                print(stats["error"],str(exc)[:180] if getattr(exc,"status_code",None)==429 else "")
            stats["seconds"] = round(time.perf_counter()-start,2)
            print(name,stats["seconds"])
            path.with_suffix(".profile.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    finally:
        Completions.create = original
    enc = tiktoken.get_encoding("o200k_harmony")
    print("Transcript tokens",len(enc.encode_ordinary(transcript)),len(enc.encode_ordinary(compress_timestamped_transcript(transcript))))

if __name__ == "__main__":
    import sys
    profile(Path(sys.argv[1]))
