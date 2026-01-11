import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pickle
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config.config import *
from config.logger import get_logger

logger = get_logger(__name__)


class StoreManager:
    """
    This class handles the loading and retrieval of vector and BM25 indices.
    """
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    def get_faiss_retriever(self):
        """Loads FAISS retriever."""
        try:
            index = FAISS.load_local(
                FAISS_INDEX_PATH, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
            return index.as_retriever(
                search_type = "similarity",
                search_kwargs={
                    "k": RETRIEVAL_K_INITIAL,
                }
            )
        except Exception:
            logger.error("Failed to load FAISS retriever.")
            return None

    def get_bm25_retriever(self):
        """Loads BM25 retriever."""
        
        if not os.path.exists(BM25_FILE):
            logger.error("BM25 file not found.")
            return None
        try:
            with open(BM25_FILE, "rb") as f:
                retriever = pickle.load(f)
                retriever.k = RETRIEVAL_K_INITIAL
                return retriever
        except Exception:
            logger.error("Failed to load BM25 retriever.")
            return None