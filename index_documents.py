import os
from pydoc import doc
from dotenv import load_dotenv
import chromadb
from azure_loader import load_documents_from_azure
from github_embeddings import embed_texts


load_dotenv()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def build_index() -> None:
    chroma_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    collection_name = os.getenv("CHROMA_COLLECTION", "azure_rag_docs")

    documents = load_documents_from_azure()

    chunk_texts = []
    ids = []
    metadatas = []

    for doc in documents:
        chunks = chunk_text(doc["content"])

        for i, chunk in enumerate(chunks):
            page = doc["page"] if doc["page"] is not None else -1
            file_type = doc.get("file_type", "unknown")

            chunk_id = f"{doc['source']}-page-{page}-chunk-{i}"

            ids.append(chunk_id)
            chunk_texts.append(chunk)
            metadatas.append(
                {
                    "source": doc["source"],
                    "file_type": file_type,
                    "page": page,
                    "chunk_index": i,
                }
            )

    if not chunk_texts:
        raise ValueError("No text chunks found. Check your Azure .txt file.")

    print(f"Creating embeddings for {len(chunk_texts)} chunk(s)...")

    embeddings = embed_texts(chunk_texts)

    chroma_client = chromadb.PersistentClient(path=chroma_path)

    collection = chroma_client.get_or_create_collection(
        name=collection_name
    )

    collection.upsert(
        ids=ids,
        documents=chunk_texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    print(f"Indexed {len(chunk_texts)} chunk(s) into ChromaDB.")

    test_query = "What is RAG useful for?"
    query_embedding = embed_texts([test_query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    print("\nTest query:")
    print(test_query)

    print("\nTop result:")
    print(results["documents"][0][0])

    print("\nMetadata:")
    print(results["metadatas"][0][0])


if __name__ == "__main__":
    build_index()