import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware 
from pydantic import BaseModel
from typing import List
from src.rag_engine import RAGEngine

# Initialize App & Engine
app = FastAPI(title="SIMPLE RAG DIGITAL-HUB")
engine = RAGEngine()

# ADD CORS MIDDLEWARE 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str

class SourceReference(BaseModel):
    source: str
    title: str
    section: str

class QueryResponse(BaseModel):
    final_answer: str
    source_references: List[SourceReference]
    context: str

@app.get("/")
async def root():
    return {"message": "RAG API is running. Use POST /ask to query."}

@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        result = engine.ask(request.query)
        return QueryResponse(
            final_answer=result["answer"],
            source_references=result["sources"],
            context=result["context"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)