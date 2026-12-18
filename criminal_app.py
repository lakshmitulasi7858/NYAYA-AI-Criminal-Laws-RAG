
import os
import json
import uuid
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="NYAYA AI | Legal Intelligence Chamber",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / "secrets.env", override=True)

QDRANT_PATH = BASE_DIR / "qdrant_db_cloud"
MAPPINGS_PATH = BASE_DIR / "Data" / "processed" / "section_mappings.json"

COLLECTION_NAME = "indian_criminal_laws_hybrid"

GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")

# ---------------------------------------------------------
# 2. CONNECT TO YOUR EXISTING RAG ENGINE
# ---------------------------------------------------------

@st.cache_resource(show_spinner="Connecting to the legal intelligence engine...")
def load_rag_engine():
    import app as rag

    if not hasattr(rag, "answer_question"):
        raise RuntimeError(
            "The answer_question() function was not found in app.py."
        )

    return rag


try:
    rag = load_rag_engine()
    RAG_READY = True
    RAG_ERROR = ""
except Exception as error:
    rag = None
    RAG_READY = False
    RAG_ERROR = str(error)


# ---------------------------------------------------------
# 3. LOAD SECTION MAPPINGS
# ---------------------------------------------------------

@st.cache_data
def load_mappings():
    if not MAPPINGS_PATH.exists():
        return {}

    with open(MAPPINGS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


mappings = load_mappings()

# ---------------------------------------------------------
# 4. SESSION STATE
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_page" not in st.session_state:
    st.session_state.active_page = "Command Centre"

if "last_question" not in st.session_state:
    st.session_state.last_question = ""

if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""


def open_legal_assistant():
    st.session_state.active_page = "Legal Assistant"


# ---------------------------------------------------------
# 5. PREMIUM COURTROOM DESIGN
# ---------------------------------------------------------

st.markdown("""
<style>

/* GLOBAL */

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --navy: #0B1424;
    --navy-light: #111F34;
    --navy-card: #14243A;
    --gold: #C9A96E;
    --gold-light: #E3C995;
    --ivory: #F3EFE5;
    --muted: #A6B0BF;
    --line: rgba(201,169,110,0.22);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 85% 5%,
            rgba(201,169,110,0.08),
            transparent 28%
        ),
        linear-gradient(135deg, #091321 0%, #0D192A 55%, #101D30 100%);
    color: var(--ivory);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081321 0%, #101D2F 100%);
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] * {
    color: var(--ivory);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(201,169,110,0.10);
}

/* HEADINGS */

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--ivory) !important;
}

p, li, label {
    color: #D4D9E1;
}

.small-label {
    color: var(--gold);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 2.5px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.1rem, 4vw, 3.4rem);
    line-height: 1.12;
    color: #F5F0E5;
    margin-top: 10px;
    margin-bottom: 10px;
}

.hero-subtitle {
    color: #AEB9C8;
    font-size: 1rem;
    line-height: 1.7;
    max-width: 720px;
}

.gold-line {
    height: 2px;
    width: 72px;
    background: linear-gradient(90deg, #A77E43, #E3C995);
    margin: 18px 0;
}

/* HEADER */

.brand-mark {
    width: 52px;
    height: 52px;
    border: 1px solid rgba(201,169,110,0.55);
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(145deg, #172A42, #0B1728);
    font-size: 25px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.25);
}

.brand-name {
    font-family: 'Playfair Display', serif;
    color: #F5F0E5;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 1px;
}

.brand-caption {
    color: var(--gold);
    font-size: 0.64rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* CARDS */

.nyaya-card {
    background: linear-gradient(
        145deg,
        rgba(24,42,64,0.96),
        rgba(15,29,47,0.96)
    );
    border: 1px solid rgba(201,169,110,0.19);
    border-radius: 15px;
    padding: 22px;
    min-height: 135px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.12);
}

.metric-label {
    color: #AAB5C4;
    font-size: 0.78rem;
    letter-spacing: 1.3px;
    text-transform: uppercase;
}

.metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 2.1rem;
    color: #E6C991;
    margin-top: 9px;
}

.metric-caption {
    color: #8492A5;
    font-size: 0.77rem;
    margin-top: 4px;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    color: #F3EFE5;
    font-size: 1.45rem;
    margin-top: 1.2rem;
    margin-bottom: 0.3rem;
}

.section-description {
    color: #9DAABD;
    font-size: 0.86rem;
    margin-bottom: 1.2rem;
}

/* CHAT MESSAGES */

[data-testid="stChatMessage"] {
    background: rgba(19,35,55,0.86);
    border: 1px solid rgba(201,169,110,0.13);
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stChatMessage"] p {
    color: #E6E8EC;
    line-height: 1.75;
}

/* LEGAL COMMAND BAR */

[data-testid="stChatInput"] {
    background: transparent !important;
    border: none !important;
    padding-top: 12px;
}

[data-testid="stChatInput"] > div {
    background: linear-gradient(
        135deg,
        #14263D 0%,
        #101E31 100%
    ) !important;
    border: 1px solid rgba(201,169,110,0.65) !important;
    border-radius: 18px !important;
    padding: 8px 10px 8px 15px !important;
    box-shadow:
        0 0 0 1px rgba(201,169,110,0.05),
        0 12px 35px rgba(0,0,0,0.28) !important;
    transition: all 0.25s ease !important;
}

[data-testid="stChatInput"] > div:focus-within {
    border-color: #E3C995 !important;
    box-shadow:
        0 0 0 3px rgba(201,169,110,0.12),
        0 12px 40px rgba(0,0,0,0.35) !important;
}

[data-testid="stChatInput"] textarea {
    color: #F5F0E5 !important;
    background: transparent !important;
    font-size: 0.98rem !important;
    line-height: 1.6 !important;
    caret-color: #E3C995 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #AAB5C4 !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"] button {
    background: linear-gradient(
        145deg,
        #E0C18A,
        #B68D51
    ) !important;
    border-radius: 12px !important;
    border: none !important;
    width: 43px !important;
    height: 43px !important;
    transition: all 0.2s ease !important;
}

[data-testid="stChatInput"] button:hover {
    background: #F0D7A6 !important;
    transform: translateY(-2px);
}

[data-testid="stChatInput"] button svg {
    color: #172337 !important;
    fill: #172337 !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        135deg,
        #D8B77F,
        #B78D50
    );
    color: #152238 !important;
    border: 1px solid rgba(227,201,149,0.7);
    border-radius: 9px;
    font-weight: 700;
    padding: 0.55rem 1rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #E9CD9B;
    color: #101D30 !important;
    border-color: #F0D7A6;
    transform: translateY(-1px);
}

/* SECONDARY BUTTONS */

button[kind="secondary"] {
    background: rgba(201,169,110,0.08) !important;
    color: #E7D3AE !important;
    border: 1px solid rgba(201,169,110,0.35) !important;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid rgba(201,169,110,0.22);
}

.stTabs [data-baseweb="tab"] {
    color: #AEB9C8;
    background: transparent;
    padding: 12px 18px;
}

.stTabs [aria-selected="true"] {
    color: #E3C995 !important;
    border-bottom-color: #C9A96E !important;
}

/* INPUTS */

.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    background: #14243A !important;
    color: #F3EFE5 !important;
    border-color: rgba(201,169,110,0.35) !important;
    border-radius: 9px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #8795A8 !important;
}

/* EXPANDERS */

.streamlit-expanderHeader {
    color: #E3C995 !important;
    background: rgba(20,36,58,0.7);
    border-radius: 8px;
}

/* DIVIDER */

hr {
    border-color: rgba(201,169,110,0.18) !important;
}

/* STATUS */

.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    background: #61C795;
    border-radius: 50%;
    margin-right: 7px;
    box-shadow: 0 0 10px rgba(97,199,149,0.5);
}

.status-text {
    color: #AFC7B9;
    font-size: 0.78rem;
}

/* INFO PANEL */

.info-panel {
    background: rgba(20,36,58,0.75);
    border: 1px solid rgba(201,169,110,0.18);
    border-radius: 13px;
    padding: 18px;
    color: #D5DCE5;
    line-height: 1.7;
}

.gold-text {
    color: #E3C995;
}

.footer {
    text-align: center;
    color: #78879A;
    font-size: 0.75rem;
    padding: 25px 0 10px;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero-title {
        font-size: 2rem;
    }

    .nyaya-card {
        margin-bottom: 10px;
    }
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# 6. REUSABLE UI COMPONENTS
# ---------------------------------------------------------

def render_brand():
    st.markdown("""
    <div style="display:flex;align-items:center;gap:13px;margin-bottom:25px;">
        <div class="brand-mark">⚖️</div>
        <div>
            <div class="brand-name">NYAYA AI</div>
            <div class="brand-caption">Legal Intelligence System</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_hero(eyebrow, title, subtitle):
    st.markdown(f"""
    <div class="small-label">{eyebrow}</div>
    <div class="hero-title">{title}</div>
    <div class="gold-line"></div>
    <div class="hero-subtitle">{subtitle}</div>
    """, unsafe_allow_html=True)


def render_metric(label, value, caption):
    st.markdown(f"""
    <div class="nyaya-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def get_collection_count():
    try:
        if rag is None:
            return None

        if hasattr(rag, "client"):
            result = rag.client.count(
                collection_name=COLLECTION_NAME,
                exact=True
            )
            return result.count

    except Exception:
        pass

    return None



def extract_response_text(value):
    """Extract readable answer text from structured RAG results."""

    if isinstance(value, str):
        return value

    if isinstance(value, dict):
        if value.get("type") == "text":
            return value.get("text", "")

        for key in ["answer", "response", "content", "output", "text"]:
            if key in value:
                extracted = extract_response_text(value[key])
                if extracted:
                    return extracted

        return ""

    if isinstance(value, (list, tuple)):
        parts = []

        for item in value:
            # Ignore retrieved LangChain documents
            if hasattr(item, "page_content"):
                continue

            extracted = extract_response_text(item)

            if extracted:
                parts.append(extracted)

        return "\n\n".join(parts)

    return ""


def ask_legal_question(question):

    if not RAG_READY:
        return f"Legal research engine unavailable: {RAG_ERROR}"

    try:
        result = rag.answer_question(question)

        answer = extract_response_text(result)

        if answer.strip():
            return answer

        return "No readable answer was returned. Please try again."

    except Exception as error:
        return f"An error occurred while generating the answer: {error}"


# ---------------------------------------------------------
# 7. SIDEBAR
# ---------------------------------------------------------

with st.sidebar:
    render_brand()

    st.markdown(
        '<div class="small-label">Navigation</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigate",
        [
            "Command Centre",
            "Legal Assistant",
            "Section Mapping",
            "Document Vault",
            "System Architecture"
        ],
        key="active_page",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        '<div class="small-label">System Status</div>',
        unsafe_allow_html=True
    )

    if RAG_READY:
        st.markdown(
            '<span class="status-dot"></span>'
            '<span class="status-text">RAG Engine Connected</span>',
            unsafe_allow_html=True
        )
    else:
        st.error("RAG Engine Offline")

    if GEMINI_KEY:
        st.markdown(
            '<span class="status-dot"></span>'
            '<span class="status-text">Gemini API Key Loaded</span>',
            unsafe_allow_html=True
        )
    else:
        st.warning("Gemini API key not found in secrets.env")

    if QDRANT_PATH.exists():
        st.markdown(
            '<span class="status-dot"></span>'
            '<span class="status-text">Local Qdrant Folder Found</span>',
            unsafe_allow_html=True
        )
    else:
        st.error("Qdrant folder not found")

    st.divider()

    st.markdown("""
    <div class="info-panel">
        <div class="small-label">Legal Knowledge Base</div>
        <br>
        <b class="gold-text">BNS 2023</b><br>
        <b class="gold-text">BNSS 2023</b><br>
        <b class="gold-text">BSA 2023</b><br>
        <b class="gold-text">BPR&D Handbook</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="footer">NYAYA AI · Legal Research Platform</div>',
        unsafe_allow_html=True
    )


# ---------------------------------------------------------
# 8. COMMAND CENTRE
# ---------------------------------------------------------

if page == "Command Centre":

    render_hero(
        "THE LEGAL INTELLIGENCE CHAMBER",
        "Justice begins with knowledge.",
        "An intelligent legal research platform built around India's "
        "new criminal law framework. Explore statutory provisions, "
        "compare legacy laws, and retrieve grounded legal information."
    )

    st.write("")

    total_points = get_collection_count()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_metric(
            "Legal Frameworks",
            "04",
            "BNS · BNSS · BSA · BPR&D"
        )

    with col2:
        render_metric(
            "Indexed Documents",
            f"{total_points:,}" if total_points is not None else "—",
            "Live Qdrant collection count"
        )

    with col3:
        render_metric(
            "Retrieval System",
            "HYBRID",
            "Dense + Sparse Search"
        )

    with col4:
        render_metric(
            "AI Engine",
            "GEMINI",
            "Grounded answer generation"
        )

    st.markdown(
        '<div class="section-heading">Enter the Legal Intelligence Chamber</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Ask a question, research a legal provision, or compare criminal laws.'
        '</div>',
        unsafe_allow_html=True
    )

    st.button(
        "Open Legal Assistant",
        use_container_width=True,
        on_click=open_legal_assistant
    )

    st.markdown(
        '<div class="section-heading">Explore Research Areas</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="nyaya-card">
            <div class="small-label">01 · Statutory Research</div>
            <h3>Explore Criminal Laws</h3>
            <p>Understand provisions, offences, punishments and procedures
            under India's new criminal laws.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="nyaya-card">
            <div class="small-label">02 · Legal Comparison</div>
            <h3>Legacy Law Mapping</h3>
            <p>Explore the transition from IPC, CrPC and IEA to BNS,
            BNSS and BSA.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="nyaya-card">
            <div class="small-label">03 · Knowledge Retrieval</div>
            <h3>Document Intelligence</h3>
            <p>Search legal documents using hybrid retrieval and
            AI-powered question answering.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Research at a Glance</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-panel">
        <b class="gold-text">Core research capabilities</b><br><br>
        • Natural-language legal question answering<br>
        • Hybrid dense and sparse retrieval<br>
        • Legacy-to-new criminal law section mapping<br>
        • Retrieval-grounded responses<br>
        • PDF document ingestion and indexing
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# 9. LEGAL ASSISTANT
# ---------------------------------------------------------

elif page == "Legal Assistant":

    render_hero(
        "AI-POWERED LEGAL RESEARCH",
        "Legal Assistant",
        "Ask questions about criminal law in natural language. "
        "NYAYA AI retrieves relevant legal material and generates "
        "an answer based on the available knowledge base."
    )

    st.write("")

    st.markdown(
        '<div class="small-label">Suggested research questions</div>',
        unsafe_allow_html=True
    )

    suggestions = [
        "Explain BNS Section 318.",
        "What replaced IPC Section 420?",
        "Explain the FIR procedure under BNSS.",
        "What are the conditions under BSA Section 63?"
    ]

    suggestion_cols = st.columns(2)

    for index, suggestion in enumerate(suggestions):
        with suggestion_cols[index % 2]:
            if st.button(
                suggestion,
                key=f"suggestion_{index}",
                use_container_width=True
            ):
                st.session_state.messages.append(
                    {"role": "user", "content": suggestion}
                )
                with st.spinner("Researching the legal provisions..."):
                    answer = ask_legal_question(suggestion)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
                st.rerun()

    st.divider()

    st.markdown(
        '<div class="section-heading">Research Conversation</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.messages:
        st.markdown("""
        <div class="info-panel">
            <div class="small-label">Welcome to NYAYA AI</div>
            <h3>What would you like to research today?</h3>
            <p>
                Ask about an offence, punishment, legal section,
                criminal procedure, or the transition from an older
                law to the new criminal law framework.
            </p>
        </div>
        """, unsafe_allow_html=True)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask NYAYA AI about an offence, legal section, punishment, or procedure..."
    )

    if question:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.spinner("Searching legal knowledge and preparing your answer..."):
            answer = ask_legal_question(question)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        st.session_state.last_question = question
        st.session_state.last_answer = answer

        st.rerun()

    if st.session_state.messages:
        if st.button("Clear Conversation", type="secondary"):
            st.session_state.messages = []
            st.rerun()

    st.markdown("""
    <div class="footer">
        AI-generated legal research · Verify important information
        against the cited Bare Act and applicable law.
    </div>
    """, unsafe_allow_html=True)



# ---------------------------------------------------------
# 10. SECTION MAPPING
# ---------------------------------------------------------

elif page == "Section Mapping":

    render_hero(
        "LEGACY LAW CROSS-REFERENCE",
        "Section Mapping",
        "Explore the transition from the Indian Penal Code, Code of "
        "Criminal Procedure and Indian Evidence Act to their new legal "
        "frameworks."
    )

    st.write("")

    if not mappings:
        st.warning(
            "Section mapping file was not found. "
            "Check Data/processed/section_mappings.json."
        )

    else:
        search_term = st.text_input(
            "Search for a section or legal provision",
            placeholder="Example: IPC 420, CrPC 154, IEA 65B"
        )

        if search_term:
            parts = search_term.strip().upper().split()

            act_mapping = {
                "IPC": "IPC_to_BNS",
                "CRPC": "CrPC_to_BNSS",
                "IEA": "IEA_to_BSA"
            }

            selected_act = None
            section_number = parts[-1]

            if len(parts) > 1 and parts[0] in act_mapping:
                selected_act = act_mapping[parts[0]]

            matches = []

            if selected_act:
                results = mappings.get(selected_act, {}).get(section_number)
                if results:
                    matches = results
            else:
                for act, sections in mappings.items():
                    results = sections.get(section_number, [])
                    if results:
                        matches.extend(
                            results if isinstance(results, list) else [results]
                        )

            if matches:
                st.success(f"Found {len(matches)} matching result(s).")

                for entry in matches:
                    with st.container(border=True):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.caption(entry["old_act"])
                            st.subheader(
                                f"Section {entry['old_section']}"
                            )
                            st.write(entry["old_title"])

                        with col2:
                            st.caption(entry["new_act"])
                            new_section = entry["new_title"].split(".")[0].strip()
                            st.subheader(f"Section {new_section}")
                            

            else:
                st.info("No matching section was found.")

        st.divider()

        st.markdown(
            '<div class="section-heading">Available Legal Transitions</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("""
            <div class="nyaya-card">
                <div class="small-label">Indian Penal Code</div>
                <h3>IPC → BNS</h3>
                <p>Indian Penal Code, 1860 to Bharatiya Nyaya Sanhita, 2023.</p>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown("""
            <div class="nyaya-card">
                <div class="small-label">Criminal Procedure</div>
                <h3>CrPC → BNSS</h3>
                <p>Code of Criminal Procedure, 1973 to Bharatiya Nagarik
                Suraksha Sanhita, 2023.</p>
            </div>
            """, unsafe_allow_html=True)

        with c3:
            st.markdown("""
            <div class="nyaya-card">
                <div class="small-label">Evidence Law</div>
                <h3>IEA → BSA</h3>
                <p>Indian Evidence Act, 1872 to Bharatiya Sakshya
                Adhiniyam, 2023.</p>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("View complete section mapping data"):
            st.json(mappings)


# ---------------------------------------------------------
# 11. DOCUMENT VAULT
# ---------------------------------------------------------

elif page == "Document Vault":

    render_hero(
        "LEGAL DOCUMENT MANAGEMENT",
        "Document Vault",
        "Upload additional legal PDFs to expand the research knowledge base."
    )

    st.write("")

    st.markdown("""
    <div class="info-panel">
        <b class="gold-text">Document ingestion workflow</b><br><br>
        01 · Upload a PDF document<br>
        02 · Extract document text using Docling<br>
        03 · Split text into searchable chunks<br>
        04 · Generate embeddings and add documents to Qdrant
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    uploaded_file = st.file_uploader(
        "Select a legal PDF document",
        type=["pdf"],
        help="Upload a PDF to add its content to the existing legal knowledge base."
    )

    if uploaded_file is not None:
        st.success(f"Selected document: {uploaded_file.name}")

        if st.button("Process and Add to Knowledge Base", use_container_width=True):

            if not RAG_READY:
                st.error("RAG engine is not connected. Check app.py.")
            elif not hasattr(rag, "qdrant_hybrid"):
                st.error(
                    "The qdrant_hybrid vector store was not found in app.py. "
                    "Check the vector store variable name."
                )
            else:
                try:
                    from docling.document_converter import DocumentConverter
                    from langchain_text_splitters import RecursiveCharacterTextSplitter
                    from langchain_core.documents import Document

                    progress = st.progress(0)
                    status = st.empty()

                    temp_path = BASE_DIR / f"temp_{uuid.uuid4().hex}.pdf"

                    try:
                        with open(temp_path, "wb") as file:
                            file.write(uploaded_file.getvalue())

                        status.info("Extracting PDF content...")
                        converter = DocumentConverter()
                        result = converter.convert(str(temp_path))
                        markdown_text = result.document.export_to_markdown()

                        progress.progress(30)

                        if not markdown_text.strip():
                            raise ValueError(
                                "No readable text was extracted from this PDF."
                            )

                        status.info("Splitting document into searchable chunks...")

                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1200,
                            chunk_overlap=180
                        )

                        chunks = splitter.split_text(markdown_text)

                        if not chunks:
                            raise ValueError(
                                "The PDF did not produce any text chunks."
                            )

                        progress.progress(60)

                        upload_id = uuid.uuid4().hex

                        documents = []

                        for index, chunk in enumerate(chunks):
                            documents.append(
                                Document(
                                    page_content=chunk,
                                    metadata={
                                        "act": f"Uploaded PDF: {uploaded_file.name}",
                                        "doc_type": "Uploaded_Document",
                                        "source": uploaded_file.name,
                                        "uploaded_document": True,
                                        "upload_id": upload_id,
                                        "chunk_index": index,
                                        "uploaded_at": datetime.now().isoformat()
                                    }
                                )
                            )

                        status.info("Adding document chunks to the existing Qdrant collection...")

                        rag.qdrant_hybrid.add_documents(documents)

                        progress.progress(100)
                        status.success("Document successfully added!")

                        st.success(
                            f"Successfully indexed {len(documents)} chunks "
                            f"from {uploaded_file.name}."
                        )

                        st.info(
                            "The existing knowledge base was retained. "
                            "The uploaded document was appended to the collection."
                        )

                    finally:
                        if temp_path.exists():
                            temp_path.unlink()

                except Exception as error:
                    st.error(f"Document processing failed: {error}")

    st.divider()

    st.markdown(
        '<div class="section-heading">Knowledge Base Documents</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="nyaya-card">
        <div class="small-label">Core legal collection</div>
        <h3>Indian Criminal Laws</h3>
        <p>BNS 2023 · BNSS 2023 · BSA 2023 · BPR&D BNS Handbook</p>
        <p class="metric-caption">
            Stored in the existing Qdrant hybrid collection.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# 12. SYSTEM ARCHITECTURE
# ---------------------------------------------------------

elif page == "System Architecture":

    render_hero(
        "UNDER THE HOOD",
        "System Architecture",
        "An overview of the technologies and processing pipeline powering "
        "the NYAYA AI legal research system."
    )

    st.write("")

    st.markdown(
        '<div class="section-heading">Technology Stack</div>',
        unsafe_allow_html=True
    )

    architecture = [
        ("PDF Processing", "Docling", "Extracts text and structure from legal PDFs."),
        ("Text Processing", "Recursive Character Splitter", "Creates searchable text chunks."),
        ("Embeddings", "BGE-M3", "Converts legal text into dense vector representations."),
        ("Vector Database", "Qdrant", "Stores and retrieves legal document vectors."),
        ("Sparse Retrieval", "BM25", "Finds relevant text using keyword-based retrieval."),
        ("Hybrid Retrieval", "Dense + Sparse", "Combines semantic and keyword search."),
        ("Language Model", "Gemini", "Generates answers using retrieved legal context."),
        ("Application", "Streamlit", "Provides the interactive legal research interface.")
    ]

    for title, technology, description in architecture:
        st.markdown(f"""
        <div class="nyaya-card" style="min-height:unset;margin-bottom:12px;">
            <div class="small-label">{title}</div>
            <h3 style="margin-bottom:5px;">{technology}</h3>
            <p style="margin:0;">{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">RAG Processing Pipeline</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-panel">
        <div class="gold-text"><b>01 · User Query</b></div>
        User submits a legal question.
        <hr>
        <div class="gold-text"><b>02 · Query Processing</b></div>
        The question is prepared for legal retrieval.
        <hr>
        <div class="gold-text"><b>03 · Hybrid Retrieval</b></div>
        Dense and sparse search retrieve relevant legal documents.
        <hr>
        <div class="gold-text"><b>04 · Context Preparation</b></div>
        Relevant retrieved material is passed to the language model.
        <hr>
        <div class="gold-text"><b>05 · Answer Generation</b></div>
        Gemini generates an answer grounded in the retrieved context.
        <hr>
        <div class="gold-text"><b>06 · Final Response</b></div>
        The user receives a legal research response with available sources.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Project Information</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="nyaya-card">
        <div class="small-label">Project</div>
        <h3>Indian Criminal Laws RAG System</h3>
        <p>
            An AI-powered legal research assistant designed to support
            information retrieval and understanding of India's new
            criminal law framework.
        </p>
        <p class="metric-caption">
            NYAYA AI · Legal Intelligence & Research System
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# 13. FOOTER
# ---------------------------------------------------------

st.markdown("""
<div class="footer">
    NYAYA AI &nbsp;·&nbsp; INDIAN CRIMINAL LAW INTELLIGENCE
    <br><br>
    AI-assisted legal research. Not a substitute for professional legal advice.
</div>
""", unsafe_allow_html=True)
