# AI Meeting Intelligence

Transcribes and analyzes meetings, with timestamped search across YouTube videos and local audio/video.

## Result

| Audio length | Processing time | Speed | Seconds per audio minute |
|---|---:|---:|---:|
| 36.78 min | 449.43 sec | 4.91x real time | 12.22 |

This was one benchmark run. CUDA was used for local Whisper transcription and embedding generation; Groq handled LLM analysis through its API. Processing times can vary with the recording and API response times.

## The problem

Long meeting recordings are hard to review for decisions, tasks, and unanswered questions. The goal is to make them searchable without replaying the full recording.

## What I built

The app accepts a local audio/video file or YouTube link, transcribes English with Whisper or Hinglish with Sarvam AI, then uses Groq for summaries and meeting details. ChromaDB indexes timestamped transcript chunks (500 characters with 50-character overlap) for semantic search; queries retrieve the top 5 matches.

In a separate benchmark, transcript compression reduced estimated input tokens by 85% (9,080 to 1,358) by merging transcript segments and shortening timestamps.

```mermaid
flowchart LR
    A[YouTube or local file] --> B[Download and convert audio]
    B --> C{Language}
    C -->|English| D[Whisper]
    C -->|Hinglish| E[Sarvam API slices]
    D --> F[Timestamped transcript]
    E --> F
    F --> G[Groq: title, summary, and meeting details]
    F --> H[Embeddings and ChromaDB]
    H --> I[Question retrieval]
    I --> J[Groq answer with timestamp]
```

## Trade-offs

- Whisper handles English audio locally in one WAV, avoiding extra slicing but using local compute. Sarvam supports Hinglish in 25-second API calls, but needs a key, network access, and multiple requests.
- Timestamped ChromaDB indexes make meeting search traceable, but add indexing time and storage.

## What broke

- Extraction results varied: the processing run returned some structured items but failed to produce open questions; a separate extraction test returned 0 action items, 0 decisions, and 3 questions. Retrieval keyword recall averaged 11.11% across 3 queries, so extraction and search quality need more testing.
- The first full run stopped on a stale variable name in token compression; that bug is fixed. A later run stopped when Groq returned HTTP 429 for its request limit.
- Extractors currently receive plain text, so their source timestamps may be missing. Speaker identification is not included.

## Dashboard and demo

_Add a dashboard screenshot here._

_Add a demo video link here._

## Run

Requires Python 3.12+, FFmpeg, and a Groq API key. Hinglish also needs a Sarvam API key.

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Add your API keys to `.env` before starting the app.
