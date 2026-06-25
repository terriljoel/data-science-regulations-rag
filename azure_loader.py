import os
import tempfile
from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient
from pypdf import PdfReader


load_dotenv()


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    reader = PdfReader(pdf_path)
    pages = []

    for page_index, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                {
                    "page": page_index + 1,
                    "content": text.strip(),
                }
            )

    return pages


def load_documents_from_azure() -> list[dict]:
    connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    container_name = os.getenv("AZURE_BLOB_CONTAINER")

    if not connection_string:
        raise ValueError("Missing AZURE_STORAGE_CONNECTION_STRING in .env")

    if not container_name:
        raise ValueError("Missing AZURE_BLOB_CONTAINER in .env")

    blob_service_client = BlobServiceClient.from_connection_string(
        connection_string
    )

    container_client = blob_service_client.get_container_client(container_name)

    documents = []

    for blob in container_client.list_blobs():
        blob_name = blob.name.lower()
        blob_client = container_client.get_blob_client(blob.name)

        if blob_name.endswith(".pdf"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(blob_client.download_blob().readall())
                tmp_path = tmp.name

            try:
                pages = extract_pdf_pages(tmp_path)

                for page in pages:
                    documents.append(
                        {
                            "source": blob.name,
                            "page": page["page"],
                            "content": page["content"],
                            "file_type": "pdf",
                        }
                    )
            finally:
                os.remove(tmp_path)

        elif blob_name.endswith(".txt"):
            content = blob_client.download_blob().readall().decode("utf-8")

            documents.append(
                {
                    "source": blob.name,
                    "page": -1,
                    "content": content,
                    "file_type": "txt",
                }
            )

    return documents


if __name__ == "__main__":
    docs = load_documents_from_azure()

    print(f"Loaded {len(docs)} document section(s)\n")

    for doc in docs[:5]:
        print("=" * 80)
        print(f"Source: {doc['source']} | Page: {doc['page']}")
        print("-" * 80)
        print(doc["content"][:1000])