from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

def get_retriever(collection_name: str = "mainti_docs", k: int = 3):
    client = QdrantClient(url="http://127.0.0.1:6333", check_compatibility=False)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings
    )
    return vector_store.as_retriever(search_kwargs={"k": k})