# 🔍 Adaptive Retrieval-Augmented Generation (RAG) System

## 🚀 Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline with improvements focused on the retrieval stage.

The system introduces:

* **Adaptive retrieval** (dynamic `top_k`)
* **Reranking of retrieved context**
* **Baseline vs adaptive evaluation**
* **Semantic similarity–based evaluation**
* **Error analysis and latency tracking**

The objective is to study how retrieval quality impacts answer generation and to quantify trade-offs between **relevance and latency**.

---

## 🧠 Architecture

![Architecture](assets/architecture.png)

> Adaptive RAG pipeline with dynamic retrieval, reranking, and evaluation layers.

---

## ⚙️ Tech Stack

* **Python**
* **Sentence Transformers** (`all-MiniLM-L6-v2`)
* **FAISS** (dense vector index)
* **NVIDIA API** (Qwen LLM inference)
* NumPy, PyTorch

---

## 🔧 System Components

### 1. Query Embedding

Transforms input queries into dense vector representations using MiniLM.

### 2. Vector Retrieval (FAISS)

Performs similarity search over embedded document chunks.

### 3. Adaptive Retrieval

Selects `top_k` dynamically based on query characteristics:

* Lower `k` → reduces noise for simple queries
* Higher `k` → improves recall for complex queries

### 4. Reranking

Reorders retrieved chunks using cosine similarity to improve relevance.

### 5. Context Selection

Selects top-ranked chunks for final generation.

### 6. Generation

Uses Qwen (via NVIDIA API) to generate answers from retrieved context.

---

## 📊 Results & Analysis

![Results](assets/results.png)

> Adaptive retrieval improves similarity (~20–30%) with modest latency overhead (~10–15%).

---

## 📈 Experimental Summary

| Metric              | Baseline    | Adaptive      |
| ------------------- | ----------- | ------------- |
| Semantic Similarity | 0.62–0.64   | 0.78–0.85     |
| Avg Latency         | ~1.0s       | ~1.1s         |
| Retrieval Strategy  | Fixed top_k | Dynamic top_k |

---

## 🔬 Evaluation Methodology

* Queries evaluated against ground-truth answers
* Semantic similarity computed using embeddings
* Latency measured per query
* Comparison between:

  * Fixed retrieval (baseline)
  * Adaptive retrieval + reranking

---

## 🧪 Error Analysis

Common failure cases observed:

* **Incomplete retrieval** → missing relevant context
* **Context fragmentation** → split information across chunks
* **Ambiguous queries** → multiple possible interpretations
* **Noise from high top_k** → irrelevant chunks affecting output

---

## 🔬 Research Insights

### Key Observations

1. **Retrieval vs Generation Bottleneck**
   Most errors originated from irrelevant or incomplete retrieved context rather than limitations of the language model.

2. **Context Fragmentation**
   Smaller chunk sizes caused fragmentation, leading to incomplete answers even when relevant information was retrieved.

3. **Adaptive Retrieval Trade-off**
   Dynamic `top_k` improves recall for complex queries but introduces latency variance and potential noise at higher values.

4. **Impact of Reranking**
   Reranking improved semantic alignment between queries and retrieved chunks, especially for ambiguous queries.

5. **Evaluation Limitations**
   Exact-match accuracy underestimated system performance. Semantic similarity provided a more reliable evaluation signal.

---

### Conclusion

Improving **retrieval precision and context quality** leads to more consistent gains than scaling model size alone.

---

## 📂 Project Structure

```
rag-research/
│── data/
│── evaluation/
│── results/
│── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── retrieval.py
│   ├── adaptive.py
│   ├── reranking.py
│   ├── experiments.py
│   ├── evaluation.py
│   ├── error_analysis.py
│   ├── generator.py
│── main.py
│── requirements.txt
│── README.md
```

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py
```

Modes:

* `1` → Chat (interactive querying)
* `2` → Run experiments (evaluation + metrics)

---

## 🎯 Key Takeaway

This project demonstrates that **targeted improvements in retrieval (adaptive selection + reranking)** provide measurable gains in answer quality, with manageable latency trade-offs.

---

## 🚀 Future Work

* Query-aware adaptive retrieval using learned policies
* Hybrid retrieval (BM25 + dense vectors)
* Larger evaluation datasets
* LLM-based evaluation metrics (e.g., judge models)
