import os
import re
from dotenv import load_dotenv
import chromadb

from github_embeddings import embed_texts, get_github_client


load_dotenv()


def retrieve_relevant_chunks(question: str, n_results: int = 6) -> list[dict]:
    chroma_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    collection_name = os.getenv("CHROMA_COLLECTION", "azure_rag_docs")

    chroma_client = chromadb.PersistentClient(path=chroma_path)
    collection = chroma_client.get_collection(name=collection_name)

    question_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index, (content, metadata, distance) in enumerate(
        zip(documents, metadatas, distances),
        start=1,
    ):
        chunks.append(
            {
                "citation_id": f"S{index}",
                "content": content,
                "source": metadata.get("source", "unknown"),
                "file_type": metadata.get("file_type", "unknown"),
                "page": metadata.get("page", -1),
                "chunk_index": metadata.get("chunk_index", "unknown"),
                "distance": distance,
            }
        )

    return chunks


def build_cited_context(chunks: list[dict]) -> str:
    context_blocks = []

    for chunk in chunks:
        page_label = (
            f"Page: {chunk['page']}"
            if chunk["page"] != -1
            else "Page: not applicable"
        )

        context_blocks.append(
            f"""
[{chunk["citation_id"]}]
Source: {chunk["source"]}
File type: {chunk["file_type"]}
{page_label}
Chunk: {chunk["chunk_index"]}
Content:
{chunk["content"]}
""".strip()
        )

    return "\n\n---\n\n".join(context_blocks)


def build_sources(chunks: list[dict]) -> str:
    lines = []

    for chunk in chunks:
        if chunk["page"] == -1:
            location = "TXT file"
        else:
            location = f"page {chunk['page']}"

        lines.append(
            f"[{chunk['citation_id']}] "
            f"{chunk['source']} | {location} | "
            f"chunk {chunk['chunk_index']} | "
            f"distance {chunk['distance']:.4f}"
        )

    return "\n".join(lines)


def answer_has_citation(answer: str) -> bool:
    return bool(re.search(r"\[S\d+\]", answer))


def answer_with_rag(question: str) -> dict:
    model = os.getenv("GITHUB_MODEL", "openai/gpt-4o-mini")
    client = get_github_client()

    chunks = retrieve_relevant_chunks(question)

    if not chunks:
        return {
            "answer": "I do not know based on the provided documents.",
            "sources": "No sources retrieved.",
            "retrieved_chunks": [],
            "citation_warning": True,
        }

    cited_context = build_cited_context(chunks)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """
You are a university regulations assistant.

You answer questions using only the provided context.

Strict rules:
- Every factual claim must include a citation like [S1] or [S2].
- Use only citation IDs that appear in the provided context.
- Do not invent rules, deadlines, exceptions, or procedures.
- If the context does not contain the answer, say exactly:
  "I do not know based on the provided documents."
- If multiple documents conflict, say that the documents appear to conflict and cite both.
- Keep the answer practical and concise.
- Do not give legal advice.
""".strip(),
            },
            {
                "role": "user",
                "content": f"""
Context:
{cited_context}

Question:
{question}
""".strip(),
            },
        ],
        temperature=0.1,
        max_tokens=700,
    )

    answer = response.choices[0].message.content.strip()

    return {
        "answer": answer,
        "sources": build_sources(chunks),
        "retrieved_chunks": chunks,
        "citation_warning": not answer_has_citation(answer)
        and "I do not know based on the provided documents." not in answer,
    }


if __name__ == "__main__":
    question = input("Ask a question about your university regulations: ")

    result = answer_with_rag(question)

    print("\nAnswer:")
    print(result["answer"])

    if result["citation_warning"]:
        print(
            "\nWarning: The answer did not include citations. "
            "Check the retrieved evidence before trusting it."
        )

    print("\nSources:")
    print(result["sources"])

    print("\nRetrieved Evidence:")
    for chunk in result["retrieved_chunks"]:
        print("=" * 80)
        print(
            f"[{chunk['citation_id']}] "
            f"{chunk['source']} | "
            f"Type: {chunk['file_type']} | "
            f"Page: {chunk['page']} | "
            f"Chunk: {chunk['chunk_index']} | "
            f"Distance: {chunk['distance']:.4f}"
        )
        print("-" * 80)
        print(chunk["content"][:900])