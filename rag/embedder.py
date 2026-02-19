import logging
from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IPCEmbedder:
    """
    Handles embedding generation using sentence-transformers.
    Supports GPU automatically if available.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        logger.info(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        logger.info(f"Encoding {len(texts)} documents...")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings
