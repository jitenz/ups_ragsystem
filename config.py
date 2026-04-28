import os
from dotenv import load_dotenv

load_dotenv()

# Document Processing
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Embeddings
EMBEDDINGS_MODEL = "all-MiniLM-L6-v2"
VECTOR_DB_PATH = "data/chroma_db"

# Retrieval
TOP_K_CHUNKS = 5

# LLM
LLM_MODEL = "gpt-3.5-turbo"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 500

# Paths
DATA_RAW_DIR = "data/raw"
DATA_PROCESSED_DIR = "data/processed"

# API
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")