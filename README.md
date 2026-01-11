# 🤖 Digital Hub RAG System

## 1. Architecture Overview
This project implements an advanced Retrieval-Augmented Generation (RAG) system designed to answer questions strictly based on internal policy documents. It is fully local, cost-free, and designed to prevent hallucinations through a multi-stage retrieval pipeline.

**Pipeline Flow:**
1.  **Ingestion:** PDFs are loaded and split using a semantic structure strategy (Section-based).
2.  **Hybrid Indexing:**
    * **Dense Vector Index:** FAISS (semantic similarity).
    * **Sparse Keyword Index:** BM25 (exact keyword matching).
3.  **Retrieval & Ranking:**
    * **Hybrid Search:** Queries both FAISS and BM25.
    * **Fusion:** Results are combined using Reciprocal Rank Fusion (RRF).
    * **Re-ranking:** Top candidates are re-scored using a Cross-Encoder to filter irrelevant context.
4.  **Generation:** The top-ranked context is passed to a local LLM (Llama 3.2) with strict grounding prompts.

## 2. Tools & Technologies
* **LLM:** `llama3.2:latest` (via Ollama) - Chosen for its high performance-to-size ratio.
* **Embeddings:** `sentence-transformers/all-mpnet-base-v2` - open-source embeddings.
* **Re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` - Increases precision by scoring query-document pairs.
* **Vector Database:** FAISS (Local & Lightweight).
* **Orchestration:** LangChain Eco-system.
* **Backend:** FastAPI.
* **Frontend:** Streamlit Web App.

## 3. Design Decisions (Justifications)

### A. Semantic Chunking Strategy (vs. Recursive Character Splitter)
Instead of arbitrarily splitting text by character count (which often breaks context), I implemented a **Custom Regex Splitter** in `ingestion.py`.
* **Reasoning:** The source documents ("Employee Code of Conduct", "Remote Work Policy") follow a strict hierarchical structure (e.g., "Section I", "Section II").
* **Implementation:** The regex `r'(Section\s+[IVX]+[:\s])'` respects these natural boundaries, ensuring that an entire topic stays in one chunk. This significantly improves retrieval context compared to splitting mid-sentence.

### B. Hybrid Search (FAISS + BM25)
* **Reasoning:** Vector search often fails on specific acronyms (like "PIP" in the Performance Policy) or exact numbers (like "9:00 AM"). BM25 captures these exact keyword matches, while FAISS captures the conceptual meaning.
* **Fusion:** Reciprocal Rank Fusion (RRF) ensures that a document appearing in both lists gets a higher priority. RRF is a powerful, unsupervised algorithm for merging ranked lists from different search systems (like BM25 and FAISS) into a single, better-ranked result set, focusing on item rank position rather than raw scores.

### C. Cross-Encoder Re-ranking
* **Reasoning:** Embedding models sometimes retrieve documents that are *topically* related but don't contain the *answer*. The Cross-Encoder acts as a strict judge, filtering out "noise" before the LLM sees the text, which reduces hallucinations.

## 4. Setup Instructions

### Prerequisites
1.  **Python 3.12+**
2. Install uv with `pip install uv`
3.  **Ollama** installed and running.
    * Run: `ollama pull llama3.2:latest`

### Installation
1.  Clone the repository.
2.  Create a virtual environment:
    ```bash
    uv sync
    ```
    This will create a virtual environment and install all dependencies automatically.
    OR
    Create venv manually
    ```bash
    uv venv --python 3.12 .venv
    .venv\Scripts\activate
    uv init
    uv add -r requirements.txt
    ```
### Project Structure

```
RAG-Chatbot/
├── config/
│   ├── config.py          # Configuration settings and environment variables
│   └── logger.py          # Logging configuration
├── src/
│   ├── ingestion.py       # Document loading, chunking, index creation
│   ├── rag_engine.py      # Core RAG logic (retrieval, re-ranking, generation)
│   └── vector_store.py    # FAISS and BM25 index management
├── data/
│   ├── Domain documents/  # Source PDF files (input)
│   └── indices_storage/   # Persisted indices (generated)
│       ├── faiss/         # FAISS vector index
│       └── bm25/          # BM25 pickle file
├── main.py                # FastAPI application
├── ui.py                  # Streamlit web interface
├── .env                   # Environment variables
├── pyproject.toml         # Python project configuration
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

### Usage
1.  **Ingest Documents:**
    Places PDFs in `data/Domain documents` and run:
    ```bash
    python src/ingestion.py
    ```
2. **Run Ollama:**
    ```bash
    ollama serve 
    ```
3. **Start API Server:**
    ```bash
    python main.py
    ```
4. **Run UI:**
    ```bash
    streamlit run ui.py
    ```



