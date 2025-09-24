from qdrant_client import QdrantClient
import numpy as np
from qdrant_client.models import PointStruct

client = QdrantClient(host="localhost", port=6333)

def insert_vector(vector, img_path, idx):
    client.upsert(
    collection_name="rag_multimodale",
    points=[
        PointStruct(
                id=idx,
                vector=vector.tolist(),
                payload={"img_path": img_path}
        )
    ]
    )

def query(query_vector, limit=5):
    hits = client.search(
        collection_name="rag_multimodale",
        query_vector=query_vector,
        limit=limit
    )
    return hits

def search_images(text_query, limit=9):
    """
    Converte la query testuale in un vettore e cerca le immagini simili.
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_vector = model.encode(text_query)

    hits = query(query_vector, limit=limit)
    results = [hit.payload["img_path"] for hit in hits if "img_path" in hit.payload]
    return results
