from pathlib import Path
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.retriever import IPCRetriever
from utils.config import DATA_DIR

retriever = IPCRetriever(
    DATA_DIR / "processed" / "ipc_faiss.index",
    DATA_DIR / "processed" / "ipc_metadata.pkl",
)

results = retriever.search("who can ipc punish is there any restriction", top_k=3)

for r in results:
    print(r["section_id"], r["title"])
