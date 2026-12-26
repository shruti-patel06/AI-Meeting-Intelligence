"""Streamlit interface for the meeting transcription and analysis app."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from main import run_pipeline
from core.rag_engine import ask_question


# Page config

st.set_page_config(
    page_title="AI Meeting Intelligence",
    page_icon="🎙️",
    layout="wide",
)


# Session state

for key, default in [
    ("result", None),
    ("messages", []),
    ("processing_error", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# Styling

st.markdown("""
<style>
    .block-container { max-width: 1100px; padding-top: 2.5rem; }

    .hero { text-align: center; padding: 30px 0 15px 0; }
    .hero h1 { font-size: 2.6rem; font-weight: 750; letter-spacing: -1.5px; }
    .hero p  { color: #888; font-size: 1.05rem; }

    .step-card {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 20px;
        min-height: 130px;
    }
    .muted { color: #888; font-size: 0.9rem; }

    .ts-badge {
        font-family: monospace;
        font-size: 0.78rem;
        background: rgba(100,180,255,0.15);
        border-radius: 4px;
        padding: 1px 5px;
        margin-right: 4px;
    }
    .conf-high  { color: #22c55e; font-weight: 600; }
    .conf-med   { color: #f59e0b; font-weight: 600; }
    .conf-low   { color: #ef4444; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# Helper renderers

def _conf_class(conf: float) -> str:
    if conf >= 0.8:
        return "conf-high"
    if conf >= 0.5:
        return "conf-med"
    return "conf-low"


def _ts_badge(ts: str) -> str:
    if ts and ts != "unknown":
        return f'<span class="ts-badge">⏱ {ts}</span>'
    return ""


def _escape_md(text: str) -> str:
    """Escape pipe characters so they don't break markdown tables."""
    return str(text).replace("|", "\\|")


def render_action_items(items):
    """Show action items in a table."""
    if not items:
        st.info("No action items found.")
        return

    rows = []
    for item in items:
        conf_cls = _conf_class(item.confidence)
        conf_str = f'<span class="{conf_cls}">{item.confidence:.0%}</span>'
        ts = _ts_badge(item.source_timestamp)
        rows.append(
            f"| {_escape_md(item.task)} | {_escape_md(item.owner)} "
            f"| {_escape_md(item.deadline)} | {ts} | {conf_str} |"
        )

    header    = "| Task | Owner | Deadline | Timestamp | Confidence |"
    separator = "|------|-------|----------|-----------|------------|"
    st.markdown("\n".join([header, separator] + rows), unsafe_allow_html=True)


def render_key_decisions(decisions):
    if not decisions:
        st.info("No key decisions found.")
        return
    for dec in decisions:
        ts = _ts_badge(dec.source_timestamp)
        st.markdown(
            f"**{dec.decision}**  \n"
            f"{ts}  \n"
            f"*{dec.rationale}*",
            unsafe_allow_html=True,
        )
        st.markdown("---")


def render_open_questions(questions):
    if not questions:
        st.info("No open questions found.")
        return
    for q in questions:
        ts = _ts_badge(q.source_timestamp)
        ctx = f" — _{q.context}_" if q.context else ""
        st.markdown(
            f"**{q.question}**{ctx}  \n{ts}",
            unsafe_allow_html=True,
        )
        st.markdown("---")


# Export helper

def _build_report(result: dict) -> str:
    """Build a plain-text meeting report suitable for download."""
    lines = []
    lines.append(f"MEETING REPORT")
    lines.append(f"{'=' * 60}")
    lines.append(f"Title:        {result['title']}")
    lines.append(f"Meeting ID:   {result.get('meeting_id', '—')}")
    lines.append(f"Processed in: {result.get('processing_time_sec', '—')}s")
    lines.append("")

    for warning in result.get("warnings", []):
        lines.append(f"WARNING: {warning}")
    lines.append("")

    lines.append("SUMMARY")
    lines.append("-" * 60)
    lines.append(result["summary"])
    lines.append("")

    lines.append("ACTION ITEMS")
    lines.append("-" * 60)
    if result["action_items"]:
        for i, item in enumerate(result["action_items"], 1):
            owner    = f" — {item.owner}"          if item.owner    != "Unknown"       else ""
            deadline = f" (by {item.deadline})"    if item.deadline != "Not specified" else ""
            ts       = f" [{item.source_timestamp}]" if item.source_timestamp != "unknown" else ""
            lines.append(f"{i}. {item.task}{owner}{deadline}{ts}")
    else:
        lines.append("None found.")
    lines.append("")

    lines.append("KEY DECISIONS")
    lines.append("-" * 60)
    if result["key_decisions"]:
        for i, dec in enumerate(result["key_decisions"], 1):
            ts = f" [{dec.source_timestamp}]"      if dec.source_timestamp != "unknown" else ""
            lines.append(f"{i}. {dec.decision}{ts}")
    else:
        lines.append("None found.")
    lines.append("")

    lines.append("OPEN QUESTIONS")
    lines.append("-" * 60)
    if result["open_questions"]:
        for i, q in enumerate(result["open_questions"], 1):
            ts = f" [{q.source_timestamp}]"    if q.source_timestamp != "unknown" else ""
            lines.append(f"{i}. {q.question}{ts}")
    else:
        lines.append("None found.")
    lines.append("")

    lines.append("FULL TRANSCRIPT")
    lines.append("-" * 60)
    lines.append(result.get("timestamped_transcript", result["transcript"]))

    return "\n".join(lines)

st.markdown("""
<div class="hero">
    <h1>🎙️ AI Meeting Intelligence</h1>
    <p>
        Timestamped transcripts · Timestamp-linked insights ·
        Structured action items · Context-aware answers.
    </p>
</div>
""", unsafe_allow_html=True)


# Input screen

if st.session_state.result is None:

    left, center, right = st.columns([1, 5, 1])

    with center:
        st.write("")

        with st.form("video_input_form"):
            st.markdown("### Start with a video")
            st.caption(
                "Paste a YouTube link or enter the path to a local audio / video file."
            )

            source = st.text_input(
                "Video URL or file path",
                placeholder="https://youtube.com/watch?v=…",
                label_visibility="collapsed",
            )

            language = st.selectbox("Transcription language", ["English", "Hinglish"])

            submitted = st.form_submit_button(
                "✨  Analyze Meeting",
                use_container_width=True,
                type="primary",
            )

        if submitted:
            if not source.strip():
                st.warning("Please enter a video URL or file path.")
            else:
                st.session_state.messages = []
                st.session_state.processing_error = None

                progress_bar = st.progress(0)
                status = st.status("Initialising pipeline…", expanded=True)
                live_status = st.empty()

                def _cb(message, progress):
                    progress_bar.progress(progress)
                    live_status.info(message)

                try:
                    result = run_pipeline(
                        source=source.strip(),
                        language=language,
                        progress_callback=_cb,
                    )
                    st.session_state.result = result
                    status.update(
                        label="Analysis complete!",
                        state="complete",
                        expanded=False,
                    )
                    st.rerun()

                except Exception as exc:
                    st.session_state.processing_error = str(exc)
                    status.update(
                        label="Something went wrong",
                        state="error",
                        expanded=True,
                    )
                    st.error(f"Error: {exc}")

    # How it works
    st.write("")
    st.divider()
    st.markdown("<h3 style='text-align:center'>How it works</h3>", unsafe_allow_html=True)
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("🎧 01. Transcribe",
         "Whisper or Sarvam speech-to-text."),
        ("🧠 02. Analyze",
         "Hierarchical summarization, structured action items, decisions and questions."),
        ("🕐 03. Timestamps",
         "Every insight linked to its exact video moment, with YouTube deep-links."),
        ("💬 04. Ask Anything",
         "Timestamp-aware RAG answers grounded in the transcript."),
    ]
    for col, (title, body) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f'<div class="step-card"><h4>{title}</h4>'
                f'<p class="muted">{body}</p></div>',
                unsafe_allow_html=True,
            )


# Results dashboard

else:
    result = st.session_state.result

    if result.get("warnings"):
        st.warning("Analysis finished with limitations. Review the warnings below.")
        for warning in result["warnings"]:
            st.warning(warning)
    else:
        st.success("Meeting analysis complete")
    st.title(result["title"])

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Transcription", "✓ Done")
    col2.metric("Action items", len(result["action_items"]))
    col3.metric("Decisions", len(result["key_decisions"]))
    col4.metric("Questions", len(result["open_questions"]))
    col5.metric("Processed in", f"{result.get('processing_time_sec', '—')}s")

    with st.expander("Meeting ID (for debugging / caching)"):
        st.code(result.get("meeting_id", "unknown"))

    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📝 Summary",
        "✅ Action Items",
        "🔑 Decisions",
        "❓ Open Questions",
        "📄 Transcript",
        "🎤 Speaker View",
    ])

    with tab1:
        st.subheader("Meeting Minutes")
        st.markdown(result["summary"])

    with tab2:
        st.subheader("Action Items")
        render_action_items(result["action_items"])

    with tab3:
        st.subheader("Key Decisions")
        render_key_decisions(result["key_decisions"])

    with tab4:
        st.subheader("Open Questions")
        render_open_questions(result["open_questions"])

    with tab5:
        st.subheader("Full Transcript")
        st.text_area(
            "transcript",
            result["transcript"],
            height=400,
            label_visibility="collapsed",
        )

    with tab6:
        st.subheader("Timestamped Transcript")
        st.text_area(
            "timestamped",
            result.get("timestamped_transcript", result["transcript"]),
            height=500,
            label_visibility="collapsed",
        )

    # Chat with the meeting

    st.divider()
    st.header("💬 Chat with your meeting")
    st.caption(
        "Ask questions about the video. "
        "Answers cite the transcript timestamp."
    )

    if result.get("video_url"):
        st.info(
            f"🎬 Source video: [{result['video_url']}]({result['video_url']})  \n"
            "Timestamps in answers link directly to that moment in the video.",
            icon="ℹ️",
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your meeting…")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript…"):
                try:
                    answer = ask_question(result["rag_chain"], question)
                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as exc:
                    st.error(f"Could not generate answer: {exc}")

    st.divider()

    col_dl, col_back = st.columns([1, 4])
    with col_dl:
        report = _build_report(result)
        safe_title = result["title"].replace(" ", "_")[:40]
        st.download_button(
            label="⬇️ Download report",
            data=report,
            file_name=f"{safe_title}.txt",
            mime="text/plain",
        )
    with col_back:
        if st.button("← Analyze another meeting"):
            st.session_state.result = None
            st.session_state.messages = []
            st.session_state.processing_error = None
            st.rerun()
