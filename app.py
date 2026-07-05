# app.py

import streamlit as st
import json
import os
from rag_chain import get_answer

# ==============================
# PAGE CONFIGURATION
# ==============================
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide"
)

# ==============================
# CUSTOM CSS
# ==============================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }
    .main-title {
        font-size: 3.5rem !important;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.3rem !important;
        margin-bottom: 2rem;
    }
    html, body, [class*="css"], p, span, li, div {
        font-size: 1.15rem !important;
        line-height: 1.9 !important;
    }
    .stChatMessage p,
    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] {
        font-size: 1.2rem !important;
        line-height: 1.9 !important;
        color: #f1f5f9 !important;
    }
    [data-testid="stChatInput"] {
        padding: 10px 0 !important;
    }
    .stChatInput textarea {
        font-size: 1.15rem !important;
        min-height: 70px !important;
        padding: 16px 20px !important;
        background-color: #1e1b4b !important;
        color: white !important;
        border: 2px solid #6d28d9 !important;
        border-radius: 16px !important;
        line-height: 1.6 !important;
    }
    .stChatInput textarea::placeholder {
        font-size: 1.1rem !important;
        color: #94a3b8 !important;
    }
    .streamlit-expanderHeader,
    .streamlit-expanderHeader p {
        font-size: 1.1rem !important;
        color: #a78bfa !important;
    }
    .chunk-box {
        background: rgba(109, 40, 217, 0.15);
        border: 1px solid #6d28d9;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 10px 0;
        color: #e2e8f0 !important;
        font-size: 1.05rem !important;
        line-height: 1.8 !important;
    }
    .badge {
        display: inline-block;
        background: linear-gradient(90deg, #6d28d9, #2563eb);
        color: white;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 1rem !important;
        margin: 6px 2px;
    }
    .history-box {
        background: rgba(109, 40, 217, 0.1);
        border: 1px solid #6d28d9;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 6px 0;
        cursor: pointer;
        color: #e2e8f0 !important;
        font-size: 1rem !important;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b, #0f0c29);
        border-right: 1px solid #6d28d9;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] ol li,
    [data-testid="stSidebar"] ul li {
        color: #e2e8f0 !important;
        font-size: 1.05rem !important;
        line-height: 1.9 !important;
        margin-bottom: 8px !important;
    }
    .stButton button {
        background: linear-gradient(90deg, #6d28d9, #2563eb);
        color: white !important;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 1.05rem !important;
        width: 100%;
    }
    hr {
        border-color: #6d28d9 !important;
        opacity: 0.3;
    }
</style>
""", unsafe_allow_html=True)


# ==============================
# SAVE & LOAD CHAT HISTORY
# ==============================
CHAT_FILE = "chat_history.json"

def save_chat_history(history):
    """Saves chat history to a JSON file on disk"""
    simplified = []
    for chat in history:
        simplified.append({
            "question": chat["question"],
            "answer": chat["answer"],
            "sources": [
                s if isinstance(s, str) else s.page_content[:300]
                for s in chat["sources"]
            ]
        })
    with open(CHAT_FILE, "w") as f:
        json.dump(simplified, f, indent=2)

def load_chat_history():
    """Loads chat history from JSON file if it exists"""
    if os.path.exists(CHAT_FILE):
        with open(CHAT_FILE, "r") as f:
            return json.load(f)
    return []


# ==============================
# SESSION STATE
# ==============================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_chat_history()


# ==============================
# HEADER
# ==============================
st.markdown('<h1 class="main-title">🧠 DocuMind AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload your documents. Ask anything. Get instant AI-powered answers.</p>', unsafe_allow_html=True)
st.divider()


# ==============================
# DISPLAY CHAT HISTORY
# ==============================
for chat in st.session_state.chat_history:
    with st.chat_message("user", avatar="👤"):
        st.markdown(f"**{chat['question']}**")

    with st.chat_message("assistant", avatar="🧠"):
        st.markdown(chat["answer"])
        with st.expander("📄 View Source Chunks"):
            for i, source in enumerate(chat["sources"]):
                content = source if isinstance(source, str) else source.page_content[:300]
                st.markdown(
                    f'<div class="chunk-box"><b>Chunk {i+1}:</b><br>{content}...</div>',
                    unsafe_allow_html=True
                )


# ==============================
# CHAT INPUT
# ==============================
question = st.chat_input("💬 Ask a question about your documents...")

if question:
    with st.chat_message("user", avatar="👤"):
        st.markdown(f"**{question}**")

    with st.chat_message("assistant", avatar="🧠"):
        with st.spinner("🔍 Searching documents and generating answer..."):
            answer, sources = get_answer(question)

        st.markdown(answer)
        st.markdown(f'<span class="badge">📚 {len(sources)} source chunks used</span>', unsafe_allow_html=True)

        with st.expander("📄 View Source Chunks"):
            for i, source in enumerate(sources):
                st.markdown(
                    f'<div class="chunk-box"><b>Chunk {i+1}:</b><br>{source.page_content[:300]}...</div>',
                    unsafe_allow_html=True
                )

    # Save to session + file
    st.session_state.chat_history.append({
        "question": question,
        "answer": answer,
        "sources": sources
    })
    save_chat_history(st.session_state.chat_history)


# ==============================
# SIDEBAR
# ==============================
with st.sidebar:
    st.markdown("## 🧠 DocuMind AI")
    st.divider()

    # ---- CHAT HISTORY SECTION ----
    st.markdown("### 🕓 Previous Chats")

    if st.session_state.chat_history:
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            # Show last 10 chats
            if i >= 10:
                break
            # Truncate long questions
            short_q = chat["question"][:45] + "..." if len(chat["question"]) > 45 else chat["question"]
            st.markdown(
                f'<div class="history-box">💬 {short_q}</div>',
                unsafe_allow_html=True
            )
    else:
        st.markdown('<p style="color:#94a3b8;">No chats yet. Ask your first question!</p>', unsafe_allow_html=True)

    st.divider()

    # ---- HOW IT WORKS ----
    st.markdown("### ⚙️ How It Works")
    st.markdown("""
    1. 📄 **Load** — PDFs split into chunks
    2. 🔢 **Embed** — Chunks converted to vectors
    3. 🗄️ **Store** — Saved in FAISS database
    4. 🔍 **Search** — Top 3 relevant chunks retrieved
    5. 🤖 **Answer** — Groq LLM generates response
    """)

    st.divider()

    # ---- TECH STACK ----
    st.markdown("### 🛠️ Tech Stack")
    st.markdown("""
    - 🔗 **LangChain** — RAG pipeline
    - 🗄️ **FAISS** — Vector database
    - 🤗 **HuggingFace** — Embeddings
    - ⚡ **Groq** — Llama 3.3 LLM
    - 🎨 **Streamlit** — UI
    """)

    st.divider()

    # ---- CLEAR BUTTON ----
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        if os.path.exists(CHAT_FILE):
            os.remove(CHAT_FILE)
        st.rerun()