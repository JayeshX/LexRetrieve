import json
import logging
import pickle
from pathlib import Path
from typing import List, Dict
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import faiss
import numpy as np

from rag.embedder import IPCEmbedder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IPCIndexBuilder:
    """
    Builds FAISS index for IPC corpus.
    """

    def __init__(self, data_path: Path, output_dir: Path) -> None:
        self.data_path = data_path
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.index_file = self.output_dir / "ipc_faiss.index"
        self.metadata_file = self.output_dir / "ipc_metadata.pkl"

        self.embedder = IPCEmbedder()

    def load_data(self) -> List[Dict]:
        logger.info(f"Loading cleaned data from {self.data_path}")
        with open(self.data_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def build_index(self) -> None:
        data = self.load_data()

        texts = [entry["full_text"] for entry in data]

        embeddings = self.embedder.encode(texts)

        dimension = embeddings.shape[1]
        logger.info(f"Embedding dimension: {dimension}")

        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        logger.info(f"Total vectors indexed: {index.ntotal}")

        faiss.write_index(index, str(self.index_file))
        logger.info(f"FAISS index saved to {self.index_file}")

        with open(self.metadata_file, "wb") as f:
            pickle.dump(data, f)

        logger.info(f"Metadata saved to {self.metadata_file}")


if __name__ == "__main__":
    from utils.config import DATA_DIR

    cleaned_path = DATA_DIR / "processed" / "ipc_sections_cleaned.json"
    output_dir = DATA_DIR / "processed"

    builder = IPCIndexBuilder(cleaned_path, output_dir)
    builder.build_index()
