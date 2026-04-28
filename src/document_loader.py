import pdfplumber
import os
from pathlib import Path

class PDFLoader:
    """Load and extract text from PDF files."""
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = data_dir
    
    def load_pdf(self, pdf_path: str) -> str:
        """Extract text from a single PDF."""
        text = ""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            return text
        except Exception as e:
            print(f"Error loading {pdf_path}: {e}")
            return ""
    
    def load_all_pdfs(self) -> dict:
        """Load all PDFs from directory."""
        documents = {}
        for pdf_file in Path(self.data_dir).glob("*.pdf"):
            print(f"Loading {pdf_file.name}...")
            documents[pdf_file.name] = self.load_pdf(str(pdf_file))
        return documents
    
    def save_extracted_text(self, documents: dict, output_dir: str = "data/processed"):
        """Save extracted text to files for inspection."""
        os.makedirs(output_dir, exist_ok=True)
        for filename, text in documents.items():
            output_path = Path(output_dir) / f"{filename.replace('.pdf', '.txt')}"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(text)
            print(f"Saved: {output_path}")

# Test
if __name__ == "__main__":
    loader = PDFLoader("data/raw")
    docs = loader.load_all_pdfs()
    loader.save_extracted_text(docs)
    for filename, text in docs.items():
        print(f"{filename}: {len(text)} characters")