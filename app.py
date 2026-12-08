import os
import re
import time

import streamlit as st
from groq import Groq, RateLimitError
from youtube_transcript_api import YouTubeTranscriptApi

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="YouTube Summarizer", page_icon="🎬", layout="wide")

CHUNK_CHARS = 8000  # size of each transcript piece sent to the model
# Used only if the live model list can't be loaded
FALLBACK_MODELS = ["llama-3.1-8b-instant", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
# Models we recommend first (if your account has them)
PREFERRED_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]
# Not chat models, so we hide them
SKIP_WORDS = ("whisper", "tts", "guard", "embed", "orpheus", "playai", "safeguard", "compound", "vision")


@st.cache_data(ttl=600, show_spinner=False)
def load_models(key: str):
    """Ask Groq which chat models this API key can use right now."""
    try:
        ids = [m.id for m in Groq(api_key=key).models.list().data]
        ids = [i for i in ids if not any(w in i.lower() for w in SKIP_WORDS)]
        first = [m for m in PREFERRED_MODELS if m in ids]
        return first + sorted(i for i in ids if i not in first) or FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


# ----------------------------------------------------------------------------
# Session state (keeps data between button clicks)
# ----------------------------------------------------------------------------
for key, default in {
    "transcript": "",
    "chunks": [],
    "summary": "",
    "messages": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def extract_video_id(url: str):
    """Pull the 11-character video ID out of any common YouTube link."""
    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/shorts/([A-Za-z0-9_-]{11})",
        r"youtube\.com/embed/([A-Za-z0-9_-]{11})",
        r"youtube\.com/live/([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        match = re.search(p, url)
        if match:
            return match.group(1)
    return None


def _fetch_with_transcript_api(video_id: str) -> str:
    """Method 1: youtube-transcript-api (works with old and new versions)."""
    preferred = ["en", "en-US", "en-GB", "hi", "ur"]
    try:
        api = YouTubeTranscriptApi()  # version 1.x
    except TypeError:
        api = None

    if api is not None and hasattr(api, "fetch"):
        try:
            fetched = api.fetch(video_id, languages=preferred)
        except Exception:
            # None of the preferred languages: take whatever is available
            first = next(iter(api.list(video_id)))
            fetched = first.fetch()
        return " ".join(snippet.text for snippet in fetched)

    # Old version 0.6.x
    data = YouTubeTranscriptApi.get_transcript(video_id, languages=preferred)
    return " ".join(item["text"] for item in data)


def _fetch_with_ytdlp(video_id: str) -> str:
    """Method 2 (fallback): yt-dlp reads the captions straight from YouTube."""
    import json
    import urllib.request

    import yt_dlp

    options = {"skip_download": True, "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)

    for source in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
        if not source:
            continue
        # prefer English, otherwise the first language listed
        langs = [l for l in source if l == "en" or l.startswith("en")] or list(source)
        for lang in langs:
            for fmt in source[lang]:
                if fmt.get("ext") == "json3":
                    with urllib.request.urlopen(fmt["url"], timeout=30) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    parts = []
                    for event in data.get("events", []):
                        for seg in event.get("segs", []) or []:
                            parts.append(seg.get("utf8", ""))
                    text = " ".join("".join(parts).split())
                    if text:
                        return text
    raise RuntimeError("No captions found for this video.")


def fetch_transcript(video_id: str) -> str:
    """Try method 1, then method 2. Raise a clear error if both fail."""
    errors = []
    for name, method in (("transcript-api", _fetch_with_transcript_api), ("yt-dlp", _fetch_with_ytdlp)):
        try:
            text = method(video_id)
            if text and text.strip():
                return text
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:300]}")
    raise RuntimeError("\n\n".join(errors))


def split_into_chunks(text: str, size: int = CHUNK_CHARS):
    """Split a long transcript into pieces at sentence/word boundaries."""
    words = text.split()
    chunks, current, length = [], [], 0
    for w in words:
        current.append(w)
        length += len(w) + 1
        if length >= size:
            chunks.append(" ".join(current))
            current, length = [], 0
    if current:
        chunks.append(" ".join(current))
    return chunks


def ask_groq(client: Groq, model: str, system: str, messages: list, temperature=0.3):
    """Call Groq, and wait + retry if we hit the free-tier rate limit."""
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}] + messages,
                temperature=temperature,
                max_tokens=2500,
            )
            return response.choices[0].message.content
        except RateLimitError:
            if attempt == 3:
                raise
            st.toast(f"Rate limit reached, waiting 20s (try {attempt + 1}/3)...")
            time.sleep(20)


FINAL_FORMAT = """Write the result in Markdown using EXACTLY these sections:

## 📌 Overview
(2-3 sentences: what is this video about and who is it for)

## 📝 Summary
(a clean, well-organised summary in 2-4 short paragraphs)

## 🔑 Key Points
(5-10 bullet points with the most important ideas, facts or steps)

## ✅ Conclusion
(the main takeaway in 2-3 sentences)

Use only information from the transcript. Do not invent facts."""


def summarize(client: Groq, model: str, chunks: list) -> str:
    """Summarize the transcript. Long videos are handled in two steps."""
    if len(chunks) == 1:
        return ask_groq(
            client,
            model,
            "You are an expert at summarizing video transcripts.",
            [{"role": "user", "content": f"{FINAL_FORMAT}\n\nTRANSCRIPT:\n{chunks[0]}"}],
        )

    # Step 1: take notes on each part
    notes = []
    progress = st.progress(0.0, text="Reading the video in parts...")
    for i, chunk in enumerate(chunks, start=1):
        note = ask_groq(
            client,
            model,
            "You take concise, accurate notes from video transcripts.",
            [
                {
                    "role": "user",
                    "content": f"Part {i} of {len(chunks)} of a video transcript. "
                    f"Write detailed bullet-point notes of everything important.\n\n{chunk}",
                }
            ],
        )
        notes.append(note)
        progress.progress(i / len(chunks), text=f"Processed part {i} of {len(chunks)}")
    progress.empty()

    # Step 2: combine the notes into the final summary
    combined = "\n\n".join(notes)
    return ask_groq(
        client,
        model,
        "You are an expert at summarizing videos.",
        [{"role": "user", "content": f"{FINAL_FORMAT}\n\nNOTES FROM THE WHOLE VIDEO:\n{combined}"}],
    )


def find_relevant_chunks(question: str, chunks: list, top_k: int = 2):
    """Very simple keyword search to pick transcript parts relevant to a question."""
    q_words = {w for w in re.findall(r"\w+", question.lower()) if len(w) > 3}
    scored = []
    for chunk in chunks:
        chunk_words = set(re.findall(r"\w+", chunk.lower()))
        scored.append((len(q_words & chunk_words), chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get a free key at https://console.groq.com/keys",
    )
    available = load_models(api_key) if api_key else FALLBACK_MODELS
    model = st.selectbox("Model (loaded from your Groq account)", available)
    st.caption("Free keys have rate limits. Long videos may take a minute.")
    if st.button("🗑️ Start over"):
        for k in ("transcript", "chunks", "summary", "messages"):
            st.session_state[k] = [] if k in ("chunks", "messages") else ""
        st.rerun()

# ----------------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------------
st.title("🎬 YouTube Summarizer")
st.write("Paste a YouTube link (or a transcript), get a clean summary, then ask follow-up questions.")

tab_link, tab_text = st.tabs(["🔗 YouTube link", "📄 Paste transcript"])

with tab_link:
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    go_link = st.button("Summarize video", type="primary", key="go_link")

with tab_text:
    pasted = st.text_area("Transcript", height=200, placeholder="Paste the transcript here...")
    go_text = st.button("Summarize transcript", type="primary", key="go_text")

if go_link or go_text:
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
        st.stop()

    transcript = ""
    if go_link:
        video_id = extract_video_id(url.strip())
        if not video_id:
            st.error("That doesn't look like a valid YouTube link.")
            st.stop()
        with st.spinner("Fetching transcript..."):
            try:
                transcript = fetch_transcript(video_id)
            except Exception as e:
                st.error(
                    "Could not get the transcript. See the details below. "
                    "You can always use the 'Paste transcript' tab instead."
                )
                st.code(str(e))
                st.stop()
    else:
        transcript = pasted.strip()
        if len(transcript) < 100:
            st.error("Please paste a longer transcript.")
            st.stop()

    client = Groq(api_key=api_key)
    chunks = split_into_chunks(transcript)
    try:
        with st.spinner("Summarizing..."):
            summary = summarize(client, model, chunks)
    except Exception as e:
        st.error(f"Groq error: {e}")
        st.stop()

    st.session_state.transcript = transcript
    st.session_state.chunks = chunks
    st.session_state.summary = summary
    st.session_state.messages = []  # new video = new chat

# ----------------------------------------------------------------------------
# Show summary + chat
# ----------------------------------------------------------------------------
if st.session_state.summary:
    st.divider()
    st.markdown(st.session_state.summary)
    st.download_button(
        "⬇️ Download summary",
        st.session_state.summary,
        file_name="summary.md",
        mime="text/markdown",
    )

    with st.expander("Show full transcript"):
        st.text(st.session_state.transcript)

    st.divider()
    st.subheader("💬 Ask about this video")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a follow-up question...")
    if question:
        if not api_key:
            st.error("Please enter your Groq API key in the sidebar.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        relevant = find_relevant_chunks(question, st.session_state.chunks)
        context = "\n\n---\n\n".join(relevant)
        system = (
            "You answer questions about a YouTube video using ONLY the information below. "
            "If the answer is not in the video, say you couldn't find it in the video.\n\n"
            f"VIDEO SUMMARY:\n{st.session_state.summary}\n\n"
            f"RELEVANT TRANSCRIPT PARTS:\n{context}"
        )
        history = st.session_state.messages[-8:]  # last few messages only

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = ask_groq(Groq(api_key=api_key), model, system, history)
                except Exception as e:
                    answer = f"Sorry, something went wrong: {e}"
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
