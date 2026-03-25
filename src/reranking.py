from sentence_transformers import SentenceTransformer, util
import torch

model = SentenceTransformer("all-MiniLM-L6-v2")

def rerank_chunks(query, chunks):
    # Encode query and chunks
    query_embedding = model.encode(query, convert_to_tensor=True)
    chunk_embeddings = model.encode(chunks, convert_to_tensor=True)

    # Compute similarity
    scores = util.cos_sim(query_embedding, chunk_embeddings)[0]

    # Sort chunks by score
    sorted_indices = torch.argsort(scores, descending=True)

    reranked_chunks = [chunks[i] for i in sorted_indices]

    return reranked_chunks