import os
import dotenv
dotenv.load_dotenv()

# Paths
INDICES_BASE_PATH = "data/indices_storage"
FAISS_INDEX_PATH = os.path.join(INDICES_BASE_PATH, "faiss")
BM25_INDEX_PATH  = os.path.join(INDICES_BASE_PATH, "bm25")
BM25_FILE = os.path.join(BM25_INDEX_PATH, "bm25.pkl")



PDF_DATA = "data/Domain documents"

# Models (All Local/Free)
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")

# Embeddings & Reranking
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
RERANKER_MODEL = os.getenv("RERANKER_MODEL")

# Retrieval Settings
RETRIEVAL_K_INITIAL = 10  # Fetch more documents initially for re-ranking
RETRIEVAL_K_FINAL = 5     # Number of docs to send to LLM after re-ranking
RRF_K = 60
TEMPERATURE = 0.8
# SCORE_THRESHOLD = 0.8
VALID_SCORE = -7.0
