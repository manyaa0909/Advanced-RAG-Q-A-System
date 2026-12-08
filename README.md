[![Open App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://manya-rag-system.streamlit.app/)
# 🧠 DocuMind AI — Advanced RAG Q&A System

A production-ready AI-powered document Q&A system built using 
LangChain, FAISS, and Groq LLM. Upload any PDF and get instant, 
grounded answers with source citations.

🔗 **Live Demo:** https://manya-rag-system.streamlit.app/
🔗 **GitHub:** https://github.com/manyaa0909/Advanced-RAG-Q-A-System

---

## 🎯 Features

- 📄 **PDF Upload** — Upload any PDF document instantly
- 🔍 **Semantic Search** — Finds most relevant chunks using FAISS
- 🤖 **AI-Powered Answers** — Grounded responses via Groq LLM
- 📚 **Source Citations** — See exactly which chunks were used
- 💬 **Chat Interface** — Clean conversational UI
- 🕓 **Session History** — Chat history maintained per session

---

## 🏗️ Architecture

User uploads PDF
↓
PyPDFLoader → loads document
↓
RecursiveCharacterTextSplitter → chunks (500 chars)
↓
HuggingFace Embeddings → converts to vectors
↓
FAISS Vector Store → stores embeddings
↓
User asks question
↓
FAISS retrieves top 3 relevant chunks
↓
Groq LLM (Llama 3.3) → generates grounded answer
↓
Streamlit UI → displays answer + sources

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Framework | LangChain (LCEL) |
| Vector Database | FAISS |
| Embeddings | HuggingFace sentence-transformers |
| LLM | Groq — Llama 3.3 70B |
| UI | Streamlit |
| PDF Processing | PyPDF |
| Deployment | Streamlit Cloud |

---

## 📁 Project Structure

Advanced-RAG-Q-A-System/
│
├── docs/                  # Sample PDF documents
├── faiss_index/           # Saved FAISS vector store
│
├── ingest.py              # PDF loading, chunking, embedding
├── rag_chain.py           # RAG pipeline with Groq LLM
├── app.py                 # Streamlit UI
├── requirements.txt       # Dependencies
├── .env                   # API keys (not uploaded to GitHub)
├── .gitignore
└── README.md

---

## 🚀 Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/manyaa0909/Advanced-RAG-Q-A-System.git
cd Advanced-RAG-Q-A-System
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your Groq API key**

Create a `.env` file:
GROQ_API_KEY=your_groq_api_key_here

Get your free API key at [console.groq.com](https://console.groq.com)

**5. Run the app**
```bash
streamlit run app.py
```

---

## 💡 How to Use

1. Open the app at https://manya-rag-system.streamlit.app/
2. Upload any PDF document
3. Wait for processing to complete
4. Ask any question about your document
5. View AI answer + source chunks used

---

## 🧠 Concepts Covered

- Retrieval Augmented Generation (RAG)
- Document embeddings and vector search
- LangChain LCEL pipeline
- FAISS vector database
- LLM API integration
- Streamlit session state management
- Cloud deployment with secrets management

---

## 🔮 Future Enhancements

- [ ] User authentication with Google login
- [ ] Persistent chat history per user (Firebase)
- [ ] Multiple PDF upload support
- [ ] Wikipedia and ArXiv as additional data sources
- [ ] LangChain agents for multi-step reasoning

---

## 👩‍💻 Author

**Manya Singh**
📧 singhmanya0908@gmail.com

> 💡 Note: Chat history is session-based. Persistent per-user 
> history with authentication is planned as a future enhancement.
