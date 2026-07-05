# rag_chain.py

# ==============================
# IMPORTS
# ==============================
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# ==============================
# LOAD ENVIRONMENT VARIABLES
# ==============================
# Works both locally (.env) and on Streamlit Cloud (secrets)
# Works both locally (.env) and on Streamlit Cloud (secrets)
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    try:
        import streamlit as st
        GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
    except:
        raise ValueError("GROQ_API_KEY not found! Add it to .env or Streamlit Secrets.")


# ==============================
# LOAD FAISS VECTOR STORE
# ==============================
def load_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("Vector store loaded!")
    return vector_store


# ==============================
# CREATE RAG CHAIN
# ==============================
def create_rag_chain():
    
    # Load vector store + create retriever
    vector_store = load_vector_store()
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}  # return top 3 relevant chunks
    )

    # Load LLM
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.2
    )

    # Create prompt template
    # This tells the LLM exactly how to use the context to answer
    prompt = PromptTemplate.from_template("""
    You are a helpful assistant. Use the following context to answer the question.
    If you don't know the answer from the context, say "I don't know based on the provided documents."
    
    Context: {context}
    
    Question: {question}
    
    Answer:
    """)

    # 💡 What is a PromptTemplate?
    # It's a reusable template with placeholders {context} and {question}
    # LangChain fills these in automatically before sending to LLM

    # Build the chain using LCEL (LangChain Expression Language)
    # This is the modern way to build chains in LangChain
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 💡 How this chain works step by step:
    # 1. retriever → searches FAISS, finds top 3 chunks → fills {context}
    # 2. RunnablePassthrough → passes question as-is → fills {question}
    # 3. prompt → combines context + question into full prompt
    # 4. llm → sends prompt to Groq, gets answer
    # 5. StrOutputParser → converts LLM output to plain string

    return chain, retriever


# ==============================
# GET ANSWER
# ==============================
def get_answer(question):
    chain, retriever = create_rag_chain()
    
    # Get answer from chain
    answer = chain.invoke(question)
    
    # Get source documents separately
    sources = retriever.invoke(question)
    
    return answer, sources


# ==============================
# MAIN — Test
# ==============================
if __name__ == "__main__":
    print("=== Testing RAG Chain ===")
    
    question = "What is the main topic of this document?"
    answer, sources = get_answer(question)
    
    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {answer}")
    print(f"\nNumber of source chunks used: {len(sources)}")
    print(f"\nFirst source preview: {sources[0].page_content[:200]}")