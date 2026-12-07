"""Streamlit web UI for the College RAG Chatbot."""

import streamlit as st

from config import settings
from rag_bot import ask_college_bot

st.set_page_config(
    page_title=f"{settings.COLLEGE_NAME} - Campus AI Assistant",
    page_icon="🎓",
    layout="centered",
)

st.title(f"🎓 {settings.COLLEGE_NAME} Assistant")
st.caption("Ask about Admissions, Fee Structure, Faculty, Campus Placements, and Fests & Events.")

with st.sidebar:
    st.header("Search Settings")
    category_label = st.selectbox(
        "Filter by Topic",
        options=[
            ("All Topics", "all"),
            ("Admissions & Eligibility", "admission"),
            ("Fee Structure & Scholarships", "fee"),
            ("Faculty Directory", "faculty"),
            ("Campus Placements", "placement"),
            ("Fests, Clubs & Events", "event"),
        ],
        format_func=lambda x: x[0],
    )
    selected_category = category_label[1]

    st.divider()
    st.subheader("Quick Sample Questions")
    sample_questions = [
        "What is the annual tuition and hostel fee for B.Tech CSE?",
        "What is the eligibility criteria and last date for B.Tech admission?",
        "Who is the HOD of Computer Science and how can I contact them?",
        "What was the highest and average placement package last year?",
        "When is the annual tech fest and how do students register?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["pending_prompt"] = q

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state or not st.session_state.messages:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                f"Hello! I am the AI Campus Assistant for **{settings.COLLEGE_NAME}**. "
                "Ask me anything about admissions, fee structures, faculty contacts, "
                "campus placements, or college fests and events!"
            ),
            "sources": [],
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Official Sources"):
                for src in msg["sources"]:
                    url = src["source"]
                    title = src.get("title", url)
                    cat = src.get("category", "general")
                    if url.startswith("http"):
                        st.markdown(f"- [{title}]({url}) `{cat}`")
                    else:
                        st.markdown(f"- `{url}` (`{cat}`)")

user_input = st.chat_input("Ask a question about admissions, fees, faculty, placements, or events...")
prompt_text = st.session_state.pop("pending_prompt", None) or user_input

if prompt_text:
    history_snapshot = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt_text, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    with st.chat_message("assistant"):
        with st.spinner("Searching official college knowledge base..."):
            try:
                answer, sources = ask_college_bot(
                    query=prompt_text,
                    category_filter=selected_category,
                    chat_history=history_snapshot,
                )
                st.markdown(answer)
                if sources:
                    with st.expander("Official Sources"):
                        for src in sources:
                            url = src["source"]
                            title = src.get("title", url)
                            cat = src.get("category", "general")
                            if url.startswith("http"):
                                st.markdown(f"- [{title}]({url}) `{cat}`")
                            else:
                                st.markdown(f"- `{url}` (`{cat}`)")

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as exc:
                error_msg = f"⚠️ **Setup / Configuration Error:** {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "sources": []}
                )
