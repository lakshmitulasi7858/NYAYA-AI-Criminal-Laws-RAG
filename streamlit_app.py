
import streamlit as st
from app import answer_question

st.set_page_config(
    page_title="Indian Criminal Laws Assistant",
    page_icon="⚖️",
    layout="wide"
)

st.markdown("""

<style>
.stApp {
    background-color: #f4f6fa;
    color: #172033;
}

header[data-testid="stHeader"] {
    background-color: #101d35;
}

.main .block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

h1, h2, h3 {
    color: #142746 !important;
}

p, li, label, .stMarkdown {
    color: #26364f !important;
}

section[data-testid="stSidebar"] {
    background-color: #101d35;
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stChatMessage"] {
    background-color: #ffffff !important;
    border: 1px solid #d5dce8;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #172033 !important;
}



.stButton button {
    background-color: #c49a45;
    color: #ffffff;
    border-radius: 8px;
    border: none;
}

/* Information message box */
[data-testid="stAlert"] {
    background-color: #e8eef8 !important;
    border: 1px solid #c49a45 !important;
    border-radius: 10px;
}

[data-testid="stAlert"] p {
    color: #172b4d !important;
    font-weight: 500;
}

/* Question input box */
[data-testid="stChatInput"] {
    background-color: #ffffff !important;
    border: 2px solid #c49a45 !important;
    border-radius: 12px !important;
}

[data-testid="stChatInput"] textarea {
    color: #172033 !important;
    background-color: #ffffff !important;
    -webkit-text-fill-color: #172033 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
}

</style>

""", unsafe_allow_html=True)

st.sidebar.title("⚖️ Legal Assistant")
st.sidebar.markdown("---")
st.sidebar.subheader("Indian Criminal Laws")
st.sidebar.write("BNS 2023")
st.sidebar.write("BNSS 2023")
st.sidebar.write("BSA 2023")
st.sidebar.markdown("---")
st.sidebar.caption("Powered by Gemini, BGE-M3 and Qdrant")

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()


st.title("⚖️ Indian Criminal Laws Assistant")

st.markdown("""
<div style="
    background-color: #e8eef8;
    color: #172b4d;
    padding: 15px;
    border-left: 5px solid #c49a45;
    border-radius: 8px;
    margin-bottom: 20px;
">
<b>Your AI-powered assistant for understanding Indian criminal laws.</b>
<br>
Ask questions about BNS, BNSS and BSA 2023.
<br>
Answers are generated using indexed legal documents.
</div>
""", unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📚 View Sources"):
                for source in message["sources"]:
                    st.write(source)

question = st.chat_input("Enter your legal question here...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching legal documents..."):
            try:
                answer, sources = answer_question(question)

                if isinstance(answer, list):
                    answer = "\n".join(
                        item.get("text", "")
                        for item in answer
                        if item.get("type") == "text"
                    )

                st.markdown(answer)

                source_list = [
                    source.metadata for source in sources
                ]

                with st.expander("📚 View Sources"):
                    for source in source_list:
                        st.write(source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_list
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")

st.markdown("---")
st.caption(
    "Academic project | Indian Criminal Laws RAG System | "
    "For educational purposes, not legal advice."
)
