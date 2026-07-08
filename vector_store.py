import chromadb
from sentence_transformers import SentenceTransformer
from chromadb.utils import embedding_functions

# ── Setup ─────────────────────────────────────────────────────
client = chromadb.PersistentClient(path="./chroma_db")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="documents",
    embedding_function=sentence_transformer_ef,
    metadata={"hnsw:space": "cosine"}
)

# ── Sample documents ──────────────────────────────────────────
DOCUMENTS = [
    "Our return policy allows returns within 30 days of purchase with original receipt.",
    "Products must be unused and in original packaging for a full refund.",
    "Sale items are non-refundable and cannot be exchanged.",
    "Refunds are processed within 5-7 business days to your original payment method.",
    "To initiate a return, contact customer service at support@store.com.",
    "Shipping charges are non-refundable unless the return is due to our error.",
    "International orders are subject to different return policies.",
    "Damaged items must be reported within 48 hours of delivery.",
]

# ── Ingest — add documents to vector store ────────────────────
def ingest_documents(docs: list[str]):
    collection.add(
        documents=docs,
        ids=[f"doc_{i}" for i in range(len(docs))],
        metadatas=[{"source": "policy_doc", "chunk_id": i} for i in range(len(docs))]
    )
    print(f"Ingested {len(docs)} documents into ChromaDB")

# ── Query — retrieve similar chunks ───────────────────────────
def query_similar(question: str, n_results: int = 3) -> dict:
    results = collection.query(
        query_texts=[question],
        n_results=n_results,
        include=["documents", "distances", "metadatas"]
    )
    return results

# ── Cosine similarity manually ────────────────────────────────
import numpy as np

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def compare_embeddings(text_a: str, text_b: str) -> float:
    emb_a = embedding_model.encode(text_a).tolist()
    emb_b = embedding_model.encode(text_b).tolist()
    score = cosine_similarity(emb_a, emb_b)
    print(f"Similarity between:\n  '{text_a}'\n  '{text_b}'\n  Score: {score:.4f}")
    return score

# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    if collection.count() == 0:
        ingest_documents(DOCUMENTS)

    print(f"\nCollection has {collection.count()} documents\n")

    # Test queries
    queries = [
        "Can I return a product after a month?",
        "How long does a refund take?",
        "What if my item arrived broken?",
    ]

    for q in queries:
        print(f"\nQuery: {q}")
        results = query_similar(q, n_results=2)
        for doc, dist in zip(results["documents"][0], results["distances"][0]):
            similarity = 1 - dist
            print(f"  [{similarity:.3f}] {doc}")

    print("\n── Embedding comparison ──")
    compare_embeddings("return policy", "refund process")
    compare_embeddings("return policy", "shipping rates")
    compare_embeddings("king", "queen")
    compare_embeddings("king", "bicycle")