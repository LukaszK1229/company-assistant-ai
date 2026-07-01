import os

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient


load_dotenv()


QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

EMBEDDING_MODEL = "openai/text-embedding-3-small"
FETCH_K = 12
TOP_K = 4


openai_client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)

qdrant_client = QdrantClient(url=QDRANT_URL)


def create_query_embedding(question: str):
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question,
    )

    return response.data[0].embedding

def retrieve_from_collection(question: str, collection_name: str):
    query_vector = create_query_embedding(question)

    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=FETCH_K,
        with_payload=True,
    )

    top_results = results.points[:TOP_K]

    retrieved_chunks = []

    for point in top_results:
        retrieved_chunks.append({
            "score": point.score,
            "text": point.payload.get("text"),
            "source": point.payload.get("source"),
            "chunk_id": point.payload.get("chunk_id"),
            "document_title": point.payload.get("document_title"),
            "section": point.payload.get("section"),
        })

    return retrieved_chunks


def hr_retriever(question: str):
    return retrieve_from_collection(question, "hr_docs")


def finance_retriever(question: str):
    return retrieve_from_collection(question, "finance_docs")


def it_retriever(question: str):
    return retrieve_from_collection(question, "it_docs")

if __name__ == "__main__":
    result = finance_retriever("How access invoices?")


    for result in result:
        print(result["score"])
        print(result["text"])
        print(result["source"])
        print("---")