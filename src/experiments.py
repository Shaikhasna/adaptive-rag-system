import json
import time
from src.embedding import model
from src.generator import generate_answer
from src.adaptive import get_adaptive_k
from src.reranking import rerank_chunks


def run_experiment(vector_store, qa_file="evaluation/qa_pairs.json"):
    with open(qa_file, "r") as f:
        qa_pairs = json.load(f)

    results = []

    for qa in qa_pairs:
        question = qa["question"]
        ground_truth = qa["answer"]

        # ---------------- BASELINE ----------------
        start_time = time.time()

        query_embedding = model.encode([question])
        baseline_chunks = vector_store.search(query_embedding, top_k=5)
        baseline_chunks = rerank_chunks(question, baseline_chunks)
        baseline_context = "\n".join(baseline_chunks[:3])

        baseline_pred = generate_answer(baseline_context, question)
        baseline_time = time.time() - start_time

        # ---------------- ADAPTIVE ----------------
        start_time = time.time()

        adaptive_k = get_adaptive_k(question)
        adaptive_chunks = vector_store.search(query_embedding, top_k=adaptive_k)
        adaptive_chunks = rerank_chunks(question, adaptive_chunks)
        adaptive_context = "\n".join(adaptive_chunks[:3])

        adaptive_pred = generate_answer(adaptive_context, question)
        adaptive_time = time.time() - start_time

        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "baseline_pred": baseline_pred,
            "adaptive_pred": adaptive_pred,
            "baseline_time": baseline_time,
            "adaptive_time": adaptive_time,
            "adaptive_k": adaptive_k
        })

        print("\n==============================")
        print(f"Q: {question}")
        print(f"Baseline: {baseline_pred}")
        print(f"Adaptive: {adaptive_pred}")
        print(f"Adaptive k: {adaptive_k}")
        print(f"Baseline Time: {baseline_time:.2f}s")
        print(f"Adaptive Time: {adaptive_time:.2f}s")

    return results