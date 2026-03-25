from sentence_transformers import SentenceTransformer, util
import numpy as np

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_similarity(text1, text2):
    emb1 = model.encode(text1, convert_to_tensor=True)
    emb2 = model.encode(text2, convert_to_tensor=True)

    score = util.cos_sim(emb1, emb2).item()
    return score


def evaluate(results):
    baseline_scores = []
    adaptive_scores = []

    print("\n📊 Semantic Evaluation:")

    for r in results:
        gt = r["ground_truth"]
        baseline_pred = r["baseline_pred"]
        adaptive_pred = r["adaptive_pred"]

        base_score = semantic_similarity(gt, baseline_pred)
        adapt_score = semantic_similarity(gt, adaptive_pred)

        baseline_scores.append(base_score)
        adaptive_scores.append(adapt_score)

        print("\n----------------------")
        print("Q:", r["question"])
        print(f"Baseline Score: {base_score:.3f}")
        print(f"Adaptive Score: {adapt_score:.3f}")

    avg_base = np.mean(baseline_scores)
    avg_adapt = np.mean(adaptive_scores)

    print("\n📈 FINAL RESULTS (Semantic)")
    print(f"Baseline Avg Similarity: {avg_base:.3f}")
    print(f"Adaptive Avg Similarity: {avg_adapt:.3f}")

    return avg_base, avg_adapt