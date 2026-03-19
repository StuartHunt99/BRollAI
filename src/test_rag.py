# test_rag.py - simple command-line RAG over Narnia text index
import sys
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
import ollama

# ============= CONFIG =============
DB_PATH = "./narnia_text.db"
COLLECTION_NAME = "narnia_text_chunks"
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.1:8b-instruct-q5_K_M"
TOP_K = 4
MAX_CONTEXT_TOKENS = 4000  # rough safety limit

def main():
    # Load components
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception as e:
        print(f"Error loading collection '{COLLECTION_NAME}': {e}")
        print("Make sure the indexer ran successfully and the .db folder exists.")
        sys.exit(1)

    embedder = SentenceTransformer(EMBED_MODEL)
    print(f"Index loaded — {collection.count()} chunks available.\n")

    print("Simple Narnia RAG tester. Type your question (or 'quit' to exit).\n")

    while True:
        query = input("Question: ").strip()
        if not query or query.lower() in ('quit', 'exit', 'q'):
            print("Goodbye.")
            break

        # 1. Embed query
        query_emb = embedder.encode(query).tolist()

        # 2. Retrieve top chunks
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=TOP_K,
            include=["metadatas", "documents", "distances"]
        )

        if not results["documents"] or not results["documents"][0]:
            print("No relevant passages found.\n")
            continue

        # 3. Build context
        context_parts = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            header = f"--- Passage {i+1} (score: {dist:.4f}) ---"
            source = f"{meta['book_title']} | Ch {meta.get('chapter_number', '?')} | {meta.get('chapter_title', 'Untitled')}"
            context_parts.append(f"{header}\n{source}\n\n{doc}\n")

        full_context = "\n".join(context_parts)

        # Rough token limit check (very approximate)
        if len(full_context) > MAX_CONTEXT_TOKENS * 4:  # ~4 chars per token
            full_context = full_context[:MAX_CONTEXT_TOKENS * 4] + "\n[...truncated...]"

        # 4. Build prompt
        prompt = f"""You are an expert on The Chronicles of Narnia. Answer the question concisely and accurately using only the provided passages.

Question: {query}

Relevant passages:
{full_context}

Answer:"""

        # 5. Call Ollama
        print("\nThinking...\n")
        try:
            response = ollama.generate(
                model=LLM_MODEL,
                prompt=prompt,
                options={"temperature": 0.3, "num_predict": 600}
            )
            answer = response['response'].strip()
            print("Answer:")
            print(answer)
        except Exception as e:
            print(f"Ollama error: {e}")
            print("Make sure Ollama is running and the model is pulled.")

        print("\n" + "-"*70 + "\n")

if __name__ == "__main__":
    main()