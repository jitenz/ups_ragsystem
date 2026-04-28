"""
Minimal test to verify everything works.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_pipeline():
    print("Testing RAG Pipeline...\n")
    
    # 1. Test PDF Loader
    print("1️⃣ Testing document loader...")
    from src.document_loader import PDFLoader
    loader = PDFLoader("data/raw")
    documents = loader.load_all_pdfs()
    if documents:
        print(f"   ✅ Loaded {len(documents)} documents\n")
    else:
        print("   ⚠️ No PDFs found (expected if data/raw is empty)\n")
        return
    
    # 2. Test Text Processor
    print("2️⃣ Testing text processor...")
    from src.text_processor import TextProcessor
    processor = TextProcessor()
    chunks = processor.chunk_documents(documents)
    print(f"   ✅ Created {len(chunks)} chunks\n")
    
    # 3. Test Embeddings
    print("3️⃣ Testing embeddings manager...")
    from src.embeddings_manager import EmbeddingsManager
    embeddings = EmbeddingsManager()
    embeddings.create_collection()
    embeddings.add_chunks(chunks[:10])  # Add first 10 chunks only
    embeddings.save()
    print(f"   ✅ Embeddings created and saved\n")
    
    # 4. Test Retrieval
    print("4️⃣ Testing retrieval...")
    results = embeddings.retrieve("sustainability goals", k=3)
    print(f"   ✅ Retrieved {len(results)} results\n")
    for i, r in enumerate(results, 1):
        print(f"   Result {i}: {r['text'][:100]}...")
    
    # 5. Test LLM
    print("\n5️⃣ Testing LLM interface...")
    from src.llm_interface import LLMInterface
    llm = LLMInterface()
    response = llm.generate("What is sustainable business?")
    print(f"   ✅ LLM response:\n   {response[:100]}...\n")
    
    # 6. Test RAG
    print("6️⃣ Testing RAG pipeline...")
    from src.retriever import RAGPipeline
    rag = RAGPipeline(embeddings, llm)
    result = rag.answer_question("What are the main topics?", k=3)
    print(f"   ✅ RAG answer:\n   {result['answer'][:100]}...\n")
    
    print("✅ All tests passed!")

if __name__ == "__main__":
    test_pipeline()