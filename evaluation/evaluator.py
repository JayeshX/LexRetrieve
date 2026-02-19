import json
from typing import Dict
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.pipeline import RetrievalPipeline
from rag.baseline import BaselineLLM


class Evaluator:
    def __init__(self, pipeline, baseline):
        self.pipeline = pipeline
        self.baseline = baseline

    def evaluate(self, dataset_path: str):
        with open(dataset_path, "r") as f:
            data = json.load(f)

        results = []

        for item in data:
            query = item["query"]
            expected = set(item["expected_sections"])

            rag_output = self.pipeline.run(query)
            baseline_output = self.baseline.generate(query)

            rag_sections = set(rag_output.get("citations", []))

            rag_correct = len(expected.intersection(rag_sections)) > 0

            results.append({
                "query": query,
                "expected": list(expected),
                "rag_sections": list(rag_sections),
                "rag_correct": rag_correct,
                "baseline_answer": baseline_output
            })

        return results
