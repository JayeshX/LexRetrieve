import json
import re
from pathlib import Path
from typing import List, Dict, Set
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))



from rag.pipeline import RetrievalPipeline
from rag.baseline import BaselineLLM


# ----------------------------
# Utility Functions
# ----------------------------

def extract_section_numbers(text: str) -> Set[int]:
    """
    Extract section numbers like:
    Section 379
    section 302
    Sec 420
    """
    pattern = r"(?:Section|section|Sec)\s+(\d+)"
    matches = re.findall(pattern, text)
    return set(int(m) for m in matches)


def compute_metrics(expected: Set[int], predicted: Set[int]) -> Dict:
    tp = len(expected.intersection(predicted))
    fp = len(predicted - expected)
    fn = len(expected - predicted)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    exact_match = expected == predicted

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "exact_match": exact_match,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
    }


# ----------------------------
# Evaluation Runner
# ----------------------------

class EvaluationRunner:

    def __init__(
        self,
        index_path: Path,
        metadata_path: Path,
        dataset_path: Path,
    ):
        self.pipeline = RetrievalPipeline(index_path, metadata_path)
        self.baseline = BaselineLLM()
        self.dataset_path = dataset_path
    def run(self):

        with open(self.dataset_path, "r") as f:
            dataset = json.load(f)

        all_results = []

        total = len(dataset)

        # -------------------------
        # Aggregation variables
        # -------------------------

        # RAG metrics
        rag_top1_correct = 0
        rag_topk_correct = 0
        rag_exact_matches = 0
        rag_total_precision = 0
        rag_total_recall = 0
        rag_total_f1 = 0
        rag_total_mrr = 0
        rag_grounded_answers = 0

        # Baseline metrics
        baseline_topk_correct = 0
        baseline_hallucinations = 0
        baseline_total_precision = 0
        baseline_total_recall = 0
        baseline_total_f1 = 0

        for item in dataset:

            query = item["query"]
            expected_sections = set(item["expected_sections"])

            print(f"\nEvaluating: {query}")

            # ======================================================
            # ---------------------- RAG ----------------------------
            # ======================================================

            rag_output = self.pipeline.run(query)

            # IMPORTANT: keep order (do NOT convert to set yet)
            rag_citations_list = rag_output.get("citations", [])
            rag_citations_set = set(rag_citations_list)

            rag_metrics = compute_metrics(expected_sections, rag_citations_set)

            rag_total_precision += rag_metrics["precision"]
            rag_total_recall += rag_metrics["recall"]
            rag_total_f1 += rag_metrics["f1"]

            # Exact match
            if rag_metrics["exact_match"]:
                rag_exact_matches += 1

            # Top-1 Accuracy
            if len(rag_citations_list) > 0:
                if rag_citations_list[0] in expected_sections:
                    rag_top1_correct += 1

            # Top-K Accuracy
            if len(expected_sections.intersection(rag_citations_set)) > 0:
                rag_topk_correct += 1

            # Mean Reciprocal Rank
            rank = 0
            for idx, sec in enumerate(rag_citations_list):
                if sec in expected_sections:
                    rank = idx + 1
                    break
            if rank > 0:
                rag_total_mrr += 1 / rank

            # Grounded answer (at least one valid citation)
            if len(expected_sections.intersection(rag_citations_set)) > 0:
                rag_grounded_answers += 1

            # ======================================================
            # -------------------- BASELINE ------------------------
            # ======================================================

            baseline_answer = self.baseline.generate(query)
            baseline_sections = extract_section_numbers(baseline_answer)

            baseline_metrics = compute_metrics(expected_sections, baseline_sections)

            baseline_total_precision += baseline_metrics["precision"]
            baseline_total_recall += baseline_metrics["recall"]
            baseline_total_f1 += baseline_metrics["f1"]

            # Top-K correctness
            if len(expected_sections.intersection(baseline_sections)) > 0:
                baseline_topk_correct += 1

            # Hallucination detection
            if len(baseline_sections - expected_sections) > 0:
                baseline_hallucinations += 1

            # ======================================================
            # Store detailed result
            # ======================================================

            result = {
                "query": query,
                "expected_sections": list(expected_sections),

                "rag": {
                    "answer": rag_output.get("answer"),
                    "citations": rag_citations_list,
                    "metrics": rag_metrics,
                },

                "baseline": {
                    "answer": baseline_answer,
                    "predicted_sections": list(baseline_sections),
                    "metrics": baseline_metrics,
                },
            }

            all_results.append(result)

        # ======================================================
        # -------------------- FINAL SUMMARY -------------------
        # ======================================================

        summary = {

            "total_queries": total,

            # ----------- RAG -----------
            "rag_top1_accuracy": round(rag_top1_correct / total, 3),
            "rag_topk_accuracy": round(rag_topk_correct / total, 3),
            "rag_exact_match_accuracy": round(rag_exact_matches / total, 3),
            "rag_avg_precision": round(rag_total_precision / total, 3),
            "rag_avg_recall": round(rag_total_recall / total, 3),
            "rag_avg_f1": round(rag_total_f1 / total, 3),
            "rag_mean_reciprocal_rank": round(rag_total_mrr / total, 3),
            "rag_grounded_answer_rate": round(rag_grounded_answers / total, 3),

            # ----------- BASELINE -----------
            "baseline_topk_accuracy": round(baseline_topk_correct / total, 3),
            "baseline_avg_precision": round(baseline_total_precision / total, 3),
            "baseline_avg_recall": round(baseline_total_recall / total, 3),
            "baseline_avg_f1": round(baseline_total_f1 / total, 3),
            "baseline_hallucination_rate": round(baseline_hallucinations / total, 3),

            # ----------- IMPROVEMENT -----------
            "f1_improvement_over_baseline": round(
                (rag_total_f1 - baseline_total_f1) / total, 3
            ),
            "accuracy_improvement_over_baseline": round(
                (rag_topk_correct - baseline_topk_correct) / total, 3
            ),
        }

        print("\n==============================")
        print("EVALUATION SUMMARY")
        print("==============================")
        print(json.dumps(summary, indent=2))

        # Save results
        output_path = Path("evaluation_results.json")
        with open(output_path, "w") as f:
            json.dump({
                "summary": summary,
                "detailed_results": all_results
            }, f, indent=2)

        print(f"\nDetailed results saved to {output_path}")


# ----------------------------
# Entry Point
# ----------------------------

if __name__ == "__main__":

    index_path = Path("/data1/jayesh/legrag/data/processed/ipc_faiss.index")
    metadata_path = Path("/data1/jayesh/legrag/data/processed/ipc_metadata.pkl")
    dataset_path = Path("/data1/jayesh/legrag/evaluation/test_queries.json")

    evaluator = EvaluationRunner(
        index_path=index_path,
        metadata_path=metadata_path,
        dataset_path=dataset_path,
    )

    evaluator.run()
