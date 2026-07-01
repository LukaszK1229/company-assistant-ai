import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from pathlib import Path
from openai import OpenAI
from qdrant_client.models import Distance, VectorParams, PointStruct

load_dotenv()


COLLECTIONS = ["hr_docs", "finance_docs", "it_docs"]
VECTOR_SIZE = 1536

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

openai_client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


def create_collections(client: QdrantClient):
    existing = client.get_collections().collections
    existing_names = [collection.name for collection in existing]

    for collection_name in COLLECTIONS:
        if collection_name in existing_names:
            print(f"Collection already exists: {collection_name}")
            continue

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )

        print(f"Created collection: {collection_name}")



def load_documents():
    data_path = Path("data")

    domains = {
        "HR": "hr_docs",
        "Finance": "finance_docs",
        "IT": "it_docs",
    }

    documents = []


    for folder_name, collection_name in domains.items():
        folder_path = data_path / folder_name

        if not folder_path.exists():
            print(f"Folder not found: {folder_path}")
            continue

        for file_path in folder_path.glob("*.md"):
            content = file_path.read_text(encoding="utf-8")

            documents.append({
                "domain": folder_name,
                "collection": collection_name,
                "source": file_path.name,
                "content": content,
            })

            print(f"Loaded: {folder_name} / {file_path.name}")

    print(f"Total documents loaded: {len(documents)}")

    return documents



def chunk_documents(documents):
    chunks = []

    for document in documents:
        paragraphs = document["content"].split("\n\n")

        for index, paragraph in enumerate(paragraphs, start=1):
            text = paragraph.strip()

            if not text:
                continue

            source_name = document["source"].replace(".md","")
            domain = document["domain"].lower()


            chunk = {
                "text": text,
                "collection": document["collection"],
                "metadata": {
                    "domain": document["domain"],
                    "source": document["source"],
                    "chunk_id": f"{domain}_{source_name}_{index:03d}",
                    "document_title": source_name.replace("_", " ").title(),
                    "section": source_name.replace("_", " ").title(),
                },
            }

            chunks.append(chunk)

    print(f"Total chunks created: {len(chunks)}")

    return chunks



def upload_chunks_to_qdrant(client: QdrantClient, chunks):
    for index, chunk in enumerate(chunks, start=1):
        print(f"Processing chunk {index}/{len(chunks)}")

        embedding_response = openai_client.embeddings.create(
            model="openai/text-embedding-3-small",
            input=chunk["text"],
        )

        vector = embedding_response.data[0].embedding

        point = PointStruct(
            id=index,
            vector=vector,
            payload={
                "text": chunk["text"],
                **chunk["metadata"],
            },
        )

        client.upsert(
            collection_name=chunk["collection"],
            points=[point],
        )

        print(f"Uploaded chunk {index}/{len(chunks)} to {chunk['collection']}")

    print("Upload completed")

def main():
    client = QdrantClient(url=QDRANT_URL)

    create_collections(client)
    documents = load_documents()
    chunks = chunk_documents(documents)
    upload_chunks_to_qdrant(client, chunks)

    collections = client.get_collections()


    print("Connected to Qdrant")
    print(collections)


if __name__ == "__main__":
    main()