from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from pathlib import Path
import os
import sys
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.pipeline import RetrievalPipeline

# from baseline.baseline_llm import BaselineLLM
index_path = Path("/data1/jayesh/legrag/data/processed/ipc_faiss.index")
metadata_path = Path("/data1/jayesh/legrag/data/processed/ipc_metadata.pkl")
    
app = FastAPI(title="IPC Legal RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # demo only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize once (important!)
pipeline = RetrievalPipeline(
    index_path=Path(index_path),
    metadata_path=Path(metadata_path),
    similarity_threshold=0.35
)

# baseline = BaselineLLM()


# -------------------------
# Request Models
# -------------------------

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


# -------------------------
# Health Check
# -------------------------

@app.get("/health")
def health():
    return {"status": "running"}


# -------------------------
# RAG Endpoint
# -------------------------

@app.post("/rag")
def rag_query(request: QueryRequest):

    result = pipeline.run(request.query, top_k=request.top_k)

    return {
        "query": request.query,
        "answer": result.get("answer"),
        "citations": result.get("citations"),
    }


# # -------------------------
# # Baseline Endpoint
# # -------------------------

# @app.post("/baseline")
# def baseline_query(request: QueryRequest):

#     answer = baseline.generate(request.query)

#     return {
#         "query": request.query,
#         "answer": answer,
#     }
