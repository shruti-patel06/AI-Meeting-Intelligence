# AI Meeting Intelligence

Transcribes and analyzes meetings, with timestamped search across YouTube videos and local audio/video.

## See it in action

This edited one-minute walkthrough cuts together the useful parts of a previous run. It shows the input screen, processing output, generated meeting minutes, timestamped transcript, and chat experience. [Watch the one-minute demo](docs/demo/ai-meeting-intelligence-demo.mp4).

The benchmark recording is the [GitLab Product Marketing Meeting](https://www.youtube.com/watch?v=lBVtvOpU80Q). The app downloads its audio, transcribes it with Whisper, generates structured minutes with Groq, extracts action items, decisions and open questions, builds a timestamped ChromaDB index, and supports transcript-grounded questions.

![AI Meeting Intelligence input screen](docs/assets/landing-page.png)

Enter a YouTube link or local recording, choose the transcription language, and start the analysis.

![Generated meeting minutes](docs/assets/meeting-minutes.png)

The results page organizes the recording into a meeting overview and topic-based minutes with timestamps.

![Timestamped transcript](docs/assets/transcript.png)

The transcript remains available with timestamp context so retrieved answers and extracted insights can be checked against the recording.

![Pipeline completion output](docs/assets/pipeline-complete.png)

The pipeline reports when processing finishes and keeps the generated outputs together in the dashboard.

## Benchmarks

| Run | Audio length | Measured pipeline time | Speed | Seconds per audio minute |
|---|---:|---:|---:|---:|
| Saved benchmark run | 36.78 min | 449.43 sec | 4.91x real time | 12.22 |
| Long YouTube run (Whisper base) | 110.8 min | 2,163.5 sec | 3.07x real time | 19.52 |
| GitLab Product Marketing Meeting | 45.02 min | 1,380.6 sec | 1.96x real time | 30.67 |

The GitLab run downloaded and converted audio in about 40 seconds, transcribed 417 segments with Whisper small in 1,016 seconds, generated the title in 0.91 seconds, summarized 35 topics in 318.17 seconds, indexed 464 chunks in 15.93 seconds, and answered one RAG question in 1.07 seconds. Groq usage was 71,318 tokens across title, summary, extraction, and one RAG answer. Extraction failed on that run because the model hit its completion limit before returning valid JSON. The application reported warnings instead of presenting failed extraction as empty evidence.

The long run transcribed 2,829 segments in one full-file pass, identified 27 topics, and built the vector index with CUDA embeddings. Its structured extraction responses were incomplete. These results are retained as failure evidence rather than quality claims.

The short extraction test used a 98.4-second English meeting. Whisper produced 21 segments, and the extractor completed in 3.03 seconds with 5 action items, 4 key decisions, 2 open questions, and no warnings.

These are individual runs on different recordings, not a controlled comparison. The long-run figures are taken from the pipeline log; hardware details and model/API latency breakdowns were not recorded. Processing time can vary with recording content, hardware, and API response times.

## The problem

Long meeting recordings are hard to review for decisions, tasks, and unanswered questions. The goal is to make them searchable without replaying the full recording.

## What I built

The app accepts a local audio/video file or YouTube link, transcribes English with Whisper or Hinglish with Sarvam AI, then uses Groq for summaries and meeting details. ChromaDB indexes timestamped transcript chunks (500 characters with 50-character overlap) for semantic search; queries retrieve the top 5 matches.

Using `tiktoken` with the `o200k_harmony` encoding, timestamp-aware compression reduced one 2,829-segment transcript from 50,306 to 25,732 tokens, a 48.85% reduction. The benchmark verifies that all spoken content remains in order. This measures transcript input tokens and excludes prompt and generated-output tokens.

### Processing flow

1. **Input** — YouTube link or local audio/video file.
2. **Audio preparation** — Download or convert the source into a mono 16 kHz WAV.
3. **Transcription** — Whisper handles English, while Sarvam AI handles Hinglish slices.
4. **Meeting analysis** — Groq generates the title, minutes, action items, decisions and open questions.
5. **Search index** — Timestamped transcript chunks are embedded in ChromaDB.
6. **Questions** — RAG retrieves relevant transcript passages and returns an answer with a timestamp.

## Trade-offs

- Whisper handles English audio locally in one WAV, avoiding extra slicing but using local compute. Sarvam supports Hinglish in 25-second API calls, but needs a key, network access, and multiple requests.
- Timestamped ChromaDB indexes make meeting search traceable, but add indexing time and storage.

## What broke

- Long recordings can exceed the extractor's response limit when too much transcript is sent in one request. Extraction now splits transcripts into smaller sections, limits each response, retries invalid JSON, deduplicates results, and exposes warnings in the UI. The short-meeting test completed successfully, while the GitLab run is retained as a failure case.
- The first full run stopped on a stale variable name in token compression; that bug is fixed. A later run stopped when Groq returned HTTP 429 for its request limit.
- Extractors currently receive plain text, so their source timestamps may be missing. Speaker identification is not included.

## Run

Requires Python 3.12+, FFmpeg, and a Groq API key. Hinglish also needs a Sarvam API key.

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Add your API keys to `.env` before starting the app.
