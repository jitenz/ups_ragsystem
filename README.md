# RAG Question Answering System

Simple Retrieval-Augmented Generation (RAG) system for Q&A over PDF documents.

## Features

- 📄 PDF document ingestion
- 🔍 Semantic search with embeddings
- 🤖 LLM-powered answer generation
- 📊 Source citation
- 🎨 Streamlit web interface
- 💻 CLI alternative

## Setup

### Requirements
- Python 3.9+
- OpenAI API key (or local LLM)

### Installation

```bash
# Clone/navigate to project
cd rag-qa-system

# Install dependencies
pip install -r requirements.txt

# Create .env file
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### Folder Structure

Place your PDFs in `data/raw/`:

## Usage

### Option 1: Web Interface (Streamlit)

```bash
streamlit run app.py
```

Then:
1. Click "1️⃣ Load & Process PDFs" button
2. Click "2️⃣ Create Embeddings & DB" button
3. Type questions in the input box

### Option 2: Command Line

```bash
# First time: setup database
python cli.py --setup

# Run interactive Q&A
python cli.py
```

## Architecture
PDFs → [Loader] → Text → [Chunker] → Chunks
↓
[Embeddings]
↓
[Vector DB - Chroma]
↓
Question → [Retriever] → Top-K Chunks + [LLM] → Answer

## Design Choices

| Component | Choice | Why |
|-----------|--------|-----|
| PDF Parser | pdfplumber | Clean text extraction |
| Embeddings | sentence-transformers | Free, CPU-friendly, good quality |
| Vector DB | Chroma | Simple, built-in persistence |
| LLM | OpenAI API | Reliable, easy to use |
| UI | Streamlit | Fast prototyping |
| Chunk Size | 500 chars | ~100 words, good balance |
| Top-K | 5 | Usually sufficient for context |

## Configuration

Edit `config.py` to customize:

```python
CHUNK_SIZE = 500          # Characters per chunk
CHUNK_OVERLAP = 100       # Overlap between chunks
TOP_K_CHUNKS = 5          # Number of retrieved chunks
LLM_MODEL = "gpt-3.5-turbo"
```

## Limitations

- **No memory**: Each question is independent
- **No streaming**: Waits for full answer
- **No filtering**: All chunks weighted equally
- **Cost**: OpenAI API calls cost money
- **Latency**: Network requests can be slow

## Improvements

Future versions could add:

[ ] Query expansion (ask multiple reformulations)
[ ] Reranking (refine retrieved chunks)
[ ] Streaming output (show answer as it's generated)
[ ] Chat history (multi-turn conversations)
[ ] Local LLM (Ollama, llama2, etc.)
[ ] User feedback (thumbs up/down for evaluation)
[ ] Document management (add/remove PDFs dynamically)
[ ] Advanced filtering (search by metadata)
[ ] Cost tracking (monitor API usage)
[ ] Caching (cache repeated questions)

## Example Queries

For the UPS GRI sustainability report:

- "What are UPS's sustainability goals?"
- "What percentage of renewable energy did UPS use in 2024?"
- "How many employees does UPS have?"
- "Describe UPS's decarbonization strategy"

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No PDFs found" | Check `data/raw/` folder exists |
| "OpenAI API error" | Check `OPENAI_API_KEY` in `.env` |
| "Database not found" | Run setup button in Streamlit |
| "Out of memory" | Reduce `CHUNK_SIZE` or use smaller model |

## File Reference

- `src/document_loader.py` - PDF ingestion
- `src/text_processor.py` - Text chunking
- `src/embeddings_manager.py` - Vector database
- `src/retriever.py` - RAG pipeline
- `src/llm_interface.py` - LLM calls
- `app.py` - Streamlit UI
- `cli.py` - CLI interface
- `config.py` - Configuration

## License