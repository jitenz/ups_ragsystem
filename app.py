import streamlit as st
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.document_loader import PDFLoader
from src.text_processor import TextProcessor
from src.embeddings_manager import EmbeddingsManager
from src.retriever import RAGPipeline
from src.llm_interface import LLMInterface
from config import *


# Page config
st.set_page_config(page_title="RAG Q&A System", layout="wide")
st.title("📚 RAG Question Answering System")

# Sidebar
st.sidebar.header("Setup")

if st.sidebar.button("1️⃣ Load & Process PDFs"):
    st.sidebar.info("Loading PDFs...")
    
    loader = PDFLoader(DATA_RAW_DIR)
    documents = loader.load_all_pdfs()
    
    if documents:
        st.sidebar.success(f"Loaded {len(documents)} documents")
        st.session_state.documents = documents
    else:
        st.sidebar.error("No PDFs found in data/raw/")

if st.sidebar.button("2️⃣ Create Embeddings & DB"):
    if 'documents' not in st.session_state:
        st.sidebar.error("First load PDFs!")
    else:
        with st.spinner("Processing..."):
            # Chunk text
            processor = TextProcessor(CHUNK_SIZE, CHUNK_OVERLAP)
            chunks = processor.chunk_documents(st.session_state.documents)
            
            # Create embeddings
            embeddings_manager = EmbeddingsManager(EMBEDDINGS_MODEL, VECTOR_DB_PATH)
            embeddings_manager.create_collection()
            embeddings_manager.add_chunks(chunks)
            embeddings_manager.save()
            
            st.session_state.embeddings_manager = embeddings_manager
            st.sidebar.success("✅ Database created!")

# Main interface
st.header("Ask Questions")

col1, col2 = st.columns([3, 1])

with col1:
    query = st.text_input("Enter your question:")

with col2:
    k = st.number_input("Top-K results", min_value=1, max_value=10, value=TOP_K_CHUNKS)

if query:
    # Check if embeddings loaded
    if 'embeddings_manager' not in st.session_state:
        embeddings_manager = EmbeddingsManager(EMBEDDINGS_MODEL, VECTOR_DB_PATH)
        if not embeddings_manager.load_collection():
            st.error("❌ Database not found. Please create it first (sidebar).")
            st.stop()
        st.session_state.embeddings_manager = embeddings_manager
    
    with st.spinner("Thinking..."):
        llm = LLMInterface(LLM_MODEL)
        rag = RAGPipeline(st.session_state.embeddings_manager, llm)
        result = rag.answer_question(query, k=int(k))
    
    # Display answer
    st.subheader("Answer")
    st.write(result['answer'])
    
    # Display sources
    st.subheader("📖 Retrieved Sources")
    for i, source in enumerate(result['sources'], 1):
        with st.expander(f"Source {i}: {source['doc']} (Chunk {source['chunk_id']})"):
            st.write(source['text'])

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit, ChromaDB, and OpenAI")