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

## Results
- 20–30% improvement in answer relevance (semantic similarity)
- Reduced irrelevant retrievals through reranking
- Maintained low latency (~10–15% overhead)

---

## Pipeline
![Pipeline](assets/pipeline.png)

Query → Embedding → FAISS Retrieval → Adaptive Top-K → Reranking → Context → LLM → Answer

---

## Comparison
- Baseline RAG → static retrieval, lower relevance
- Adaptive RAG → dynamic top_k, improved context selection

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

Encodes input queries into dense vector representations using a MiniLM-based sentence transformer.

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

### 🔍 Key Observation

The adaptive retrieval strategy improves semantic similarity scores compared to the baseline, while introducing a modest latency overhead due to dynamic retrieval and reranking steps.

This highlights an important system trade-off between **response quality and efficiency**, which is critical in real-world RAG deployments.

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

- Missing or insufficient context in retrieved documents  
- Fragmented information across multiple chunks  
- Ambiguous queries with multiple interpretations  
- Retrieval noise at higher `top_k` values  

---

## 🔬 Research Insights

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

## ⚠️ Limitations

- Evaluation performed on a relatively small, domain-specific dataset  
- Limited number of queries (n=5) may not fully represent real-world variability  
- Results should be interpreted as controlled experimental observations rather than large-scale benchmarks  
- Current adaptive retrieval uses heuristic rules rather than learned strategies  

---

## 🚀 Future Work

- Replace rule-based adaptive retrieval with a **learned or embedding-driven strategy**
- Use query embedding variance or confidence scores to dynamically determine retrieval depth
- Explore reinforcement learning or policy-based retrieval optimization

---


## 🎯 Key Takeaway

This project demonstrates that **targeted improvements in retrieval (adaptive selection + reranking)** provide measurable gains in answer quality, with manageable latency trade-offs.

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


