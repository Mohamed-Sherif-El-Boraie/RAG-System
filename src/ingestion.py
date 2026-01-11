import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import os
import re
import shutil
import pickle
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

from config.config import *
from config.logger import get_logger

logger = get_logger(__name__)

class IngestionPipeline:
    """
    This class handles the ingestion of PDF documents and creates vector and BM25 indices.
    """
    def __init__(self):
        logger.info(f"Loading Embedding Model: {EMBEDDING_MODEL}...")
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    def load_and_chunk_pdfs(self, file_path: List[str]) -> List[Document]:
        """
        Load and chunk PDFs into documents.
        """
        all_chunks = []
        
        for pdf_path in file_path:
            # Load PDF
            loader = PyPDFLoader(pdf_path)
            pages = loader.load()
            
            # Combine all pages into one text block
            full_text = "\n".join([page.page_content for page in pages])
            
            # Chunk by sections
            chunks = self.chunk_by_sections(full_text, source=pdf_path)
            all_chunks.extend(chunks)
            
            logger.info(f"Loaded '{pdf_path}' → {len(chunks)} chunks")
        logger.info(all_chunks)
        return all_chunks

    def chunk_by_sections(self, text: str, source: str) -> List[Document]:
        chunks = []
        lines = text.strip().split('\n')
        title = lines[0].strip() if lines else "Unknown Document"
        
        base_filename = os.path.basename(source)
        clean_doc_name = os.path.splitext(base_filename)[0]

        section_pattern = r'(Section\s+[IVX]+[:\s])'
        parts = re.split(section_pattern, text)
        
        if len(parts) <= 1:
            return [Document(
                page_content=text,
                metadata={
                    "source": f"{clean_doc_name}::full",  # Metadata
                    "title": title,
                    "section": "full"
                }
            )]
        
        intro = parts[0].strip()
        if intro:
            chunks.append(Document(
                page_content=intro,
                metadata={
                    "source": f"{clean_doc_name}::Introduction", # Metadata
                    "title": title,
                    "section": "Introduction"
                }
            ))
        
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                section_header = parts[i].strip()
                section_content = parts[i + 1].strip()
                first_line = section_content.split('\n')[0] if section_content else ""
                section_name = f"{section_header} {first_line}".strip()
                full_content = f"{title}\n\n{section_header}{section_content}"
                
                chunks.append(Document(
                    page_content=full_content,
                    metadata={
                        "source": f"{clean_doc_name}::{section_name}",  # Metadata
                        "title": title,
                        "section": section_name
                    }
                ))
        
        return chunks
    
    def create_faiss_index(self, chunks: List[Document], persist_dir: str = FAISS_INDEX_PATH):
        """
        Create a FAISS vector store from document chunks.
        """
        # Create FAISS index
        index = FAISS.from_documents(chunks, self.embeddings)
        # Save locally
        index.save_local(persist_dir)
        logger.info(f"\nFAISS Index saved to '{persist_dir}'")
        
        return index

    def create_bm25_index(self, chunks: List[Document],  persist_dir: str = BM25_INDEX_PATH):
        """
        Create a BM25 index from document chunks.
        """
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = RETRIEVAL_K_INITIAL # Number of Documents before re-ranking
        
        os.makedirs(persist_dir, exist_ok=True)
        with open(os.path.join(persist_dir, "bm25.pkl"), "wb") as f:
                pickle.dump(bm25_retriever, f)

        logger.info(f"\nBM25 Index saved to '{persist_dir}'")
        
        return bm25_retriever

if __name__ == "__main__":

    pipeline = IngestionPipeline()
    
    if not os.path.exists(INDICES_BASE_PATH):
        os.makedirs(INDICES_BASE_PATH)

    # Process all PDFs
    if os.path.exists(PDF_DATA):
        # Collect ALL chunks from ALL PDFs first
        all_chunks = []
        pdf_files = [f for f in os.listdir(PDF_DATA) if f.endswith(".pdf")]
        
        if not pdf_files:
            logger.warning(f"No PDF files found in {PDF_DATA}")
        else:
            for file in pdf_files:
                full_path = os.path.join(PDF_DATA, file)
                chunks = pipeline.load_and_chunk_pdfs([full_path])
                all_chunks.extend(chunks)
            
            # Create indices ONCE with all chunks
            if all_chunks:
                logger.info(f"Total chunks from {len(pdf_files)} PDFs: {len(all_chunks)}")
                pipeline.create_vector_index(all_chunks)
                pipeline.create_index_bm25(all_chunks)
                logger.info("Ingestion complete!")
            else:
                logger.warning("No chunks extracted from PDFs")
    else:
        logger.error(f"Source directory {PDF_DATA} not found.")