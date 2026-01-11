import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from src.vector_store import StoreManager

from config.config import *
from config.logger import get_logger

logger = get_logger(__name__)

class RAGEngine:
    def __init__(self):
        self.store_manager = StoreManager()
        self.vector_retriever = self.store_manager.get_faiss_retriever()
        self.bm25_retriever = self.store_manager.get_bm25_retriever()
        self.reranker = CrossEncoder(RERANKER_MODEL)

        self.llm = ChatOllama(model=LLM_MODEL_NAME, temperature=TEMPERATURE, base_url=LLM_BASE_URL)
        self.prompt_template = ChatPromptTemplate.from_template(
            """
            You are a helpful assistant. Use ONLY the provided context.

            If the question is broader than the context:
            - Summarize what the context DOES cover.
            - Clearly state what is NOT covered in the context if you don't have enough information.

            If the context has zero relevant info, say: "I don't know."

            Context:
            {context}

            Question:
            {input}

            Answer:
            """
        )

    def reciprocal_rank_fusion(self, results: list[list[Document]], k=RRF_K):
        """
        Applies Reciprocal Rank Fusion (RRF) to multiple lists of documents.
        Formula: score = sum(1 / (k + rank))
        """
        fused_scores = {}

        for docs in results:
            # Iterate through the list with rank (0-indexed, so we add 1 for the formula)
            for rank, doc in enumerate(docs):
                # `index` is the unique key. 
                doc_str = doc.metadata.get("source", "")
                if not doc_str:
                    doc_str = f"{doc.metadata.get('title','')}::{doc.metadata.get('section','')}"

                if doc_str not in fused_scores:
                    fused_scores[doc_str] = {"doc": doc, "score": 0.0}
                
                # RRF Score Calculation
                fused_scores[doc_str]["score"] += 1.0 / (k + rank + 1)

        # Sort documents by their calculated RRF score in descending order
        sorted_results = sorted(
            fused_scores.values(), 
            key=lambda x: x["score"], 
            reverse=True
        )
        
        # Return only the document objects
        return [item["doc"] for item in sorted_results]


    def hybrid_retrieval(self, query: str):
        """Combines Vector and Keyword search results."""

        docs_vector = []
        docs_bm25 = []

        if self.vector_retriever:  
            try:
                docs_vector = self.vector_retriever.invoke(query)
            except Exception as e:
                logger.error(f"Vector retrieval failed: {e}")
        
        if self.bm25_retriever:  
            try:
                docs_bm25 = self.bm25_retriever.invoke(query)
            except Exception as e:
                logger.error(f"BM25 retrieval failed: {e}")

        rrf_docs = self.reciprocal_rank_fusion([docs_vector, docs_bm25], k=RRF_K)
        logger.info(f"vector={len(docs_vector)} bm25={len(docs_bm25)} rrf={len(rrf_docs)}")

        return rrf_docs

    def rerank_documents(self, query: str, docs: list):
        """Re-orders documents using a Cross-Encoder."""
        if not docs:
            return []
        
        # Prepare pairs for the Cross-Encoder
        pairs = [[query, doc.page_content] for doc in docs]
        scores = self.reranker.predict(pairs)
        # logger.info("scores: min", float(min(scores)), "max", float(max(scores)))

        
        # Zip docs with scores and sort
        scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        
        # Return top K final docs
        valid_docs = []
        for doc, score in scored_docs[:RETRIEVAL_K_FINAL]:
            logger.info(f"DEBUG SCORE: {score:.4f} | Text snippet: {doc.page_content[:100]}...")
            if score > VALID_SCORE: 
                valid_docs.append(doc)
        return valid_docs


    def ask(self, query: str):
        # 1. Hybrid Retrieval
        initial_docs = self.hybrid_retrieval(query)
        
        # 2. Re-ranking
        final_docs = self.rerank_documents(query, initial_docs)
        
        if not final_docs:
            return {
                "answer": "I don't know (No relevant documents found).", 
                "sources": [],
                "context": ""
            }

        # 3. Generation
        context_text = "\n\n".join([d.page_content for d in final_docs])
        chain = self.prompt_template | self.llm
        response = chain.invoke({"input": query, "context": context_text})
        
        # Format sources
        sources = [
            {
                "source": d.metadata.get("source", "unknown"), 
                "title": d.metadata.get("title", "unknown"),
                "section": d.metadata.get("section", "unknown")
            } 
            for d in final_docs
        ]



        return {
            "answer": response.content,
            "sources": sources,
            "context": context_text
        }