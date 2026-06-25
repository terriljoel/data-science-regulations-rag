import os
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


def get_github_client() -> OpenAI:
    token = os.getenv("GITHUB_TOKEN")
    base_url = os.getenv(
        "GITHUB_MODELS_BASE_URL",
        "https://models.github.ai/inference",
    )

    if not token:
        raise ValueError("Missing GITHUB_TOKEN in .env")

    return OpenAI(
        api_key=token,
        base_url=base_url,
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    model = os.getenv(
        "GITHUB_EMBEDDING_MODEL",
        "openai/text-embedding-3-small",
    )

    client = get_github_client()

    response = client.embeddings.create(
        model=model,
        input=texts,
    )

    return [item.embedding for item in response.data]