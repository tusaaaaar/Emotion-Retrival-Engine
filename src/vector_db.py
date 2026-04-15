import os
from pinecone import Pinecone, ServerlessSpec

# Ensure PINECONE_API_KEY is loaded in your environment variables
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
INDEX_NAME = "ramayan-all-shlokas"

def get_pinecone_index():
    if INDEX_NAME not in pc.list_indexes().names():
        raise Exception(f"Index {INDEX_NAME} does not exist in this Pinecone environment.")
    return pc.Index(INDEX_NAME)

def search_shlokas(query_vector: list, top_k: int = 2):
    """Performs KNN Cosine Similarity search in Pinecone."""
    index = get_pinecone_index()
    response = index.query(
        vector=query_vector,
        top_k=top_k, 
        include_metadata=True
    )
    return response['matches']