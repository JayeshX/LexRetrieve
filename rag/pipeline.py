import logging
from typing import Dict, List
from pathlib import Path

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.retriever import IPCRetriever

from rag.generator import IPCGenerator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class RetrievalPipeline:
    """
    Production-grade retrieval pipeline.
    
    Responsibilities:
    - Execute top-K search
    - Apply similarity threshold
    - Format structured response
    - Provide deterministic fallback
    """

    def __init__(
        self,
        index_path: Path,
        metadata_path: Path,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.retriever = IPCRetriever(index_path, metadata_path)
        self.similarity_threshold = similarity_threshold
        self.generator = IPCGenerator()


    def retrieve(self, query: str, top_k: int = 5) -> Dict:
        """
        Returns structured retrieval output.
        """

        logger.info(f"Retrieving for query: {query}")

        raw_results: List[Dict] = self.retriever.search(query, top_k=top_k)

        if not raw_results:
            return self._empty_response(query)

        # Apply similarity filtering
        filtered_results = [
            r for r in raw_results if r["score"] >= self.similarity_threshold
        ]

        if not filtered_results:
            return self._empty_response(query)

        structured_results = []

        for r in filtered_results:
            structured_results.append(
                {
                    "doc_id": r.get("doc_id"),
                    "source_type": r.get("source_type", "ipc"),
                    "source_name": r.get("source_name", "Indian Penal Code"),
                    "title": r.get("title"),
                    "section_number": r.get("section_number"),
                    "confidence": round(float(r["score"]), 4),
                    "text_excerpt": r.get("text", "")[:500],
                }
            )

        return {
            "query": query,
            "num_results": len(structured_results),
            "results": structured_results,
            "message": "Success"
        }

    def _empty_response(self, query: str) -> Dict:
        return {
            "query": query,
            "num_results": 0,
            "results": [],
            "message": "No relevant IPC section found in indexed corpus."
        }
    def run(self, query: str, top_k: int = 5) -> Dict:
        """
        Full RAG pipeline:
        - Retrieval
        - Threshold filtering
        - Grounded generation
        """

        retrieval_output = self.retrieve(query, top_k=top_k)

        if retrieval_output["num_results"] == 0:
            return {
                "query": query,
                "answer": "No relevant IPC section found.",
                "sources": [],
                "confidence": 0.0
            }

        # Reconstruct full documents for generator
        raw_results = self.retriever.search(query, top_k=top_k)

        filtered_results = [
            r for r in raw_results
            if r["score"] >= self.similarity_threshold
        ]
        filtered_results = sorted(
            filtered_results,
            key=lambda x: x["score"],
            reverse=True
        )[:2]   # limit to top 2

        # Generate grounded answer
        answer = self.generator.generate(query, filtered_results)

        # return {
        #     "query": query,
        #     "answer": answer,
        #     "num_sources": len(filtered_results),
        #     "sources": retrieval_output["results"],
        #     "confidence": max(r["score"] for r in filtered_results),
        # }
        return {
            "query": query,
            "answer": answer,
            "confidence": round(max(r["score"] for r in filtered_results), 3),
            "citations": [r["section_number"] for r in filtered_results]
        }

