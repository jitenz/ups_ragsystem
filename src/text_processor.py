import re
from typing import List, Dict

class TextProcessor:
    """Clean and chunk text."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        """
        Args:
            chunk_size: Characters per chunk (not tokens for simplicity)
            chunk_overlap: Characters of overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove common artifacts
        text = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', text)
        return text.strip()
    
    def chunk_text(self, text: str, doc_name: str = "unknown") -> List[Dict]:
        """Split text into overlapping chunks with metadata."""
        text = self.clean_text(text)
        chunks = []
        
        start = 0
        chunk_num = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            chunks.append({
                "text": chunk_text,
                "doc_name": doc_name,
                "chunk_id": chunk_num,
                "start_char": start,
                "end_char": end
            })
            
            start += self.chunk_size - self.chunk_overlap
            chunk_num += 1
        
        return chunks
    
    def chunk_documents(self, documents: Dict[str, str]) -> List[Dict]:
        """Process all documents into chunks."""
        all_chunks = []
        for doc_name, text in documents.items():
            print(f"Chunking {doc_name}...")
            chunks = self.chunk_text(text, doc_name)
            all_chunks.extend(chunks)
        
        print(f"Total chunks created: {len(all_chunks)}")
        return all_chunks

# Test
if __name__ == "__main__":
    sample_text = "This is a sample document. " * 100
    processor = TextProcessor(chunk_size=200, chunk_overlap=50)
    chunks = processor.chunk_text(sample_text, "sample.txt")
    print(f"Created {len(chunks)} chunks")
    print(f"First chunk: {chunks[0]}")