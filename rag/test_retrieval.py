from pathlib import Path
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.pipeline import RetrievalPipeline

INDEX_PATH = Path("/data1/jayesh/legrag/data/processed/ipc_faiss.index")
METADATA_PATH = Path("/data1/jayesh/legrag/data/processed/ipc_metadata.pkl")


def main() -> None:
    pipeline = RetrievalPipeline(
        index_path=INDEX_PATH,
        metadata_path=METADATA_PATH,
        similarity_threshold=0.35,
    )

    # query = "What is punishment for theft?"

    # response = pipeline.retrieve(query, top_k=1)

    # print("\n=== RETRIEVAL OUTPUT ===\n")
    # print(response)
    
    # pipeline = RetrievalPipeline(index_path, metadata_path)

    response = pipeline.run("how much an offender can be fine can be extended for?", top_k=5)

    print(response)


if __name__ == "__main__":
    main()
