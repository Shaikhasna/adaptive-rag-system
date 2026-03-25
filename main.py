from src.ingestion import load_documents
from src.chunking import chunk_documents
from src.embedding import create_embeddings, model
from src.retrieval import VectorStore
from src.generator import generate_answer
from src.experiments import run_experiment
from src.evaluation import evaluate
from src.reranking import rerank_chunks
from src.error_analysis import analyze_errors
from src.adaptive import get_adaptive_k

# STEP 1: Load documents
documents = load_documents("data")
print("Documents:", len(documents))

# STEP 2: Chunk documents
chunks = chunk_documents(documents)
print("Chunks:", len(chunks))

# STEP 3: Create embeddings
embeddings = create_embeddings(chunks)
print("Embeddings shape:", embeddings.shape)

# STEP 4: Store in FAISS
if len(embeddings.shape) < 2:
    raise ValueError("Embeddings not generated properly")

dim = embeddings.shape[1]
vector_store = VectorStore(dim)
vector_store.add(embeddings, chunks)

print("✅ RAG system ready!")

# 🔥 MODE SELECTION
mode = input("\nChoose mode: (1) Chat  (2) Run Experiments: ")

# 🚀 EXPERIMENT MODE
if mode == "2":
    print("\n🚀 Running experiments...")
    results = run_experiment(vector_store)
    baseline_acc, adaptive_acc = evaluate(results)
    analyze_errors(results)

# 💬 CHAT MODE
else:
    while True:
        query = input("\nEnter your question (or type 'exit'): ")
        
        if query.lower() == "exit":
         break
     
        query_embedding = model.encode([query])
        top_k = get_adaptive_k(query)
        print(f"🔍 Using top_k = {top_k}")

        
        retrieved_chunks = vector_store.search(query_embedding, top_k=top_k)
        # 🔥 Reranking step
        reranked_chunks = rerank_chunks(query, retrieved_chunks)

        # Use top 3 after reranking
        final_chunks = reranked_chunks[:3]

        context = "\n".join(final_chunks)

        

        answer = generate_answer(context, query)

        print("\n🧠 Answer:\n", answer)