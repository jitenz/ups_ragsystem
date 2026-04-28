from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import os
from typing import List, Dict

class EmbeddingsManager:
    """Handle embeddings and vector database."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", db_path: str = "data/chroma_db"):
        """
        Args:
            model_name: Sentence-transformers model (small, fast, free)
            db_path: Path to Chroma database
        """
        print(f"Loading embeddings model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.db_path = db_path
        
        # Initialize Chroma DB
        # settings = Settings(
        #     chroma_db_impl="duckdb+parquet",
        #     persist_directory=db_path,
        #     anonymized_telemetry=False
        # )
        self.client = chromadb.PersistentClient(path="./chroma_db")
        # self.client = chromadb.Client(Settings)
        self.collection = None
    
    def create_collection(self, collection_name: str = "documents"):
        """Create or get collection."""
        # Delete if exists
        try:
            self.client.delete_collection(name=collection_name)
        except:
            pass
        
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Collection '{collection_name}' created")
    
    def add_chunks(self, chunks: List[Dict]):
        """Add chunks to vector DB."""
        if not self.collection:
            self.create_collection()
        
        print(f"Adding {len(chunks)} chunks to database...")
        
        # Prepare data
        ids = [f"{c['doc_name']}_chunk_{c['chunk_id']}" for c in chunks]
        texts = [c['text'] for c in chunks]
        metadatas = [
            {
                "doc_name": c['doc_name'],
                "chunk_id": str(c['chunk_id']),
                "start_char": str(c['start_char']),
                "end_char": str(c['end_char'])
            }
            for c in chunks
        ]
        
        # Generate embeddings
        embeddings = self.model.encode(texts)
        embeddings = embeddings.tolist()  # Convert numpy to list
        
        # Add to Chroma
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"Successfully added {len(chunks)} chunks")
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """Retrieve top-k similar chunks."""
        # Generate query embedding
        query_embedding = self.model.encode([query])[0].tolist()
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        retrieved = []
        for i in range(len(results['documents'][0])):
            retrieved.append({
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "distance": results['distances'][0][i]
            })
        
        return retrieved
    
    # def save(self):
    #     """Persist database."""
    #     self.client.persist()
    #     print(f"Database saved to {self.db_path}")
    
    def save(self):
        # No-op: Chroma now auto-persists
        pass
    
    def load_collection(self, collection_name: str = "documents"):
        """Load existing collection."""
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"Loaded collection: {collection_name}")
            return True
        except:
            print(f"Collection '{collection_name}' not found")
            return False

# Test
if __name__ == "__main__":
    manager = EmbeddingsManager()
    
    # Test chunks
    test_chunks = [
        {"text": "UPS is a global delivery company", "doc_name": "ups.pdf", "chunk_id": 0},
        {"text": "AI engineers build machine learning systems", "doc_name": "ai.pdf", "chunk_id": 0},
    ]
    
    manager.create_collection()
    manager.add_chunks(test_chunks)
    # manager.save()
    
    # Test retrieval
    results = manager.retrieve("What is UPS?", k=2)
    for r in results:
        print(f"Document: {r['metadata']['doc_name']}")
        print(f"Text: {r['text'][:100]}...")