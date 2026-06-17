"""Streamlit chat UI for the NovaCell RAG chatbot.

Implements: free-text Q&A (FR-01), clickable sample questions (FR-02),
in-session history (FR-03), clear-conversation reset (FR-04), and
token-by-token streaming (FR-05).

Run:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import GROQ_API_KEY
from rag_chain import stream_answer
from sample_questions import SAMPLE_QUESTIONS

st.set_page_config(page_title="NovaCell Assistant", page_icon="📱", layout="centered")


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []  # FR-03: session history
    if "pending" not in st.session_state:
        st.session_state.pending = None  # question queued from a sidebar click


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("📱 NovaCell Assistant")
        st.caption("Answers grounded in FAQ, resolved tickets, and guides — never invented.")

        st.subheader("Try a sample question")
        for i, q in enumerate(SAMPLE_QUESTIONS):  # FR-02 / US-04
            if st.button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state.pending = q

        st.divider()
        if st.button("🗑️ Clear conversation", use_container_width=True):  # FR-04 / US-05
            st.session_state.messages = []
            st.session_state.pending = None
            st.rerun()

        if not GROQ_API_KEY:  # NFR-03
            st.error("GROQ_API_KEY is not set. Add it to your .env file.")


def _render_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def _answer(question: str) -> None:
    """Render the user message, then stream the grounded answer (FR-05)."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            answer_text = st.write_stream(stream_answer(question))
        except Exception as exc:
            answer_text = f"⚠️ Sorry, something went wrong: {exc}"
            st.markdown(answer_text)
    st.session_state.messages.append({"role": "assistant", "content": answer_text})


def main() -> None:
    _init_state()
    _render_sidebar()
    st.title("How can I help with your NovaCell service?")
    _render_history()

    # Always call st.chat_input so Streamlit renders the widget every cycle.
    typed = st.chat_input("Type your question…")  # FR-01
    question = st.session_state.pending or typed
    if question:
        st.session_state.pending = None
        _answer(question)


if __name__ == "__main__":
    main()
