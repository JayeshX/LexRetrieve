import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import faiss
import numpy as np

from rag.embedder import IPCEmbedder


class IPCRetriever:
    """
    Retrieves top-K IPC sections.
    """

    def __init__(self, index_path: Path, metadata_path: Path) -> None:
        self.index = faiss.read_index(str(index_path))
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        self.embedder = IPCEmbedder()

    # def search(self, query: str, top_k: int = 5) -> List[Dict]:
    #     query_vector = self.embedder.encode([query])
    #     scores, indices = self.index.search(query_vector, top_k)

    #     results = []
    #     for score, idx in zip(scores[0], indices[0]):
    #         entry = self.metadata[idx]
    #         results.append({
    #             "doc_id": "...",
    #             "source_type": "...",
    #             "source_name": "...",
    #             "score": float(score),
    #             "section_number": entry["section_number"],
    #             "section_id": entry["section_id"],
    #             "title": entry["title"],
    #             "full_text": entry["full_text"],
    #         })

    #     return results
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        query_vector = self.embedder.encode([query])
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            entry = self.metadata[idx]

            results.append({
                "doc_id": f"ipc_{entry['section_number']}",
                "source_type": "ipc",
                "source_name": "Indian Penal Code",
                "score": float(score),
                "section_number": entry["section_number"],
                "section_id": entry["section_id"],
                "title": entry["title"],
                "text": entry["full_text"],   # renamed from full_text
            })

        return results
