from src.embeddings_manager import EmbeddingsManager
from src.llm_interface import LLMInterface
from typing import Dict, List

class RAGPipeline:
    """Complete RAG pipeline."""
    
    def __init__(self, embeddings_manager: EmbeddingsManager, llm: LLMInterface):
        self.retriever = embeddings_manager
        self.llm = llm
    
    def retrieve_context(self, query: str, k: int = 5) -> tuple[List[Dict], str]:
        """Retrieve relevant chunks."""
        results = self.retriever.retrieve(query, k=k)
        
        # Combine chunks into context
        context = "\n---\n".join([r['text'] for r in results])
        
        return results, context
    
    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using LLM."""
        prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {query}

Answer:"""
        
        answer = self.llm.generate(prompt)
        return answer
    
    def answer_question(self, query: str, k: int = 5) -> Dict:
        """Complete RAG pipeline: retrieve + generate."""
        print(f"Question: {query}")
        
        # Retrieve
        retrieved_chunks, context = self.retrieve_context(query, k=k)
        
        # Generate
        answer = self.generate_answer(query, context)
        
        # Format result
        return {
            "question": query,
            "answer": answer,
            "sources": [
                {
                    "text": r['text'][:200] + "...",
                    "doc": r['metadata']['doc_name'],
                    "chunk_id": r['metadata']['chunk_id']
                }
                for r in retrieved_chunks
            ]
        }

# Test
if __name__ == "__main__":
    from src.llm_interface import LLMInterface
    
    embeddings = EmbeddingsManager()
    embeddings.load_collection()
    
    llm = LLMInterface()
    
    rag = RAGPipeline(embeddings, llm)
    result = rag.answer_question("What does UPS do?", k=3)
    
    print(f"\nQuestion: {result['question']}")
    print(f"Answer: {result['answer']}")
    print(f"\nSources:")
    for src in result['sources']:
        print(f"  - {src['doc']} (chunk {src['chunk_id']})")