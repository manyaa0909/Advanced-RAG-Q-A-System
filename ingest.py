# IMPORTS

from langchain_community.document_loaders import PyPDFLoader  
# PyPDFLoader → reads PDF files and converts them into LangChain "Document" objects

from langchain_text_splitters import RecursiveCharacterTextSplitter  
# RecursiveCharacterTextSplitter → splits long documents into smaller chunks

from langchain_community.embeddings import HuggingFaceEmbeddings  
# HuggingFaceEmbeddings → converts text chunks into numbers (vectors/embeddings)

from langchain_community.vectorstores import FAISS  
# FAISS → stores all embeddings and lets us search through them

import os  
# os → to work with file paths and folders



# STEP 1 — LOAD DOCUMENTS

def load_documents(docs_folder="docs"):
    """
    Reads all PDF files from the docs/ folder
    Returns a list of Document objects
    """
    all_documents = []
    
    # Loop through every file in the docs folder
    for filename in os.listdir(docs_folder):
        if filename.endswith(".pdf"):  # only process PDF files
            filepath = os.path.join(docs_folder, filename)
            print(f"Loading: {filename}")
            
            loader = PyPDFLoader(filepath)  # reads the PDF
            documents = loader.load()       # converts to Document objects
            all_documents.extend(documents) # adds to our list
    
    print(f"Total pages loaded: {len(all_documents)}")
    return all_documents



# STEP 2 — SPLIT INTO CHUNKS

def split_documents(documents):
    """
    Splits large documents into smaller overlapping chunks
    So the LLM doesn't get overwhelmed with too much text at once
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # each chunk = max 500 characters
        chunk_overlap=50     # 50 characters overlap between chunks
                             # overlap ensures we don't lose context at boundaries
    )
    
    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    return chunks



# STEP 3 — CREATE EMBEDDINGS & SAVE TO FAISS

def create_vector_store(chunks):
    """
    Converts text chunks into embeddings (vectors)
    Stores them in FAISS for fast similarity search
    """
    print("Loading embedding model...")
    
    # This model converts text → numbers (vectors)
    # all-MiniLM-L6-v2 is a small, fast, free model from HuggingFace
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    print("Creating FAISS vector store...")
    # FAISS takes all chunks + converts each to a vector + stores them
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Save to disk so we don't have to re-create every time
    vector_store.save_local("faiss_index")
    print("Vector store saved to faiss_index/")
    
    return vector_store



# MAIN — Run everything

if __name__ == "__main__":
    print("=== Starting Document Ingestion ===")
    
    documents = load_documents()     # Step 1
    chunks = split_documents(documents)  # Step 2
    create_vector_store(chunks)      # Step 3
    
    print("=== Ingestion Complete! ===")