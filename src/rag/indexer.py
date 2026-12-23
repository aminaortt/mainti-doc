import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

def index_pdf(file_path: str, collection_name: str = "mainti_docs"):
    # 1. Charger le PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"{len(documents)} pages chargées.")

    # 2. Découper en morceaux
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    print(f"{len(chunks)} morceaux créés.")

    # 3. Créer les embeddings avec Ollama
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # 4. Se connecter à Qdrant
    client = QdrantClient(url="http://localhost:6333", check_compatibility=False)

    # 5. Créer la collection si elle n'existe pas
    # La dimension doit correspondre à celle du modèle d'embedding (nomic-embed-text = 768)
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )
        print(f"Collection '{collection_name}' créée.")

    # 6. Stocker les documents
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings
    )
    vector_store.add_documents(chunks)
    print(f"Documents indexés dans la collection '{collection_name}'.")

if __name__ == "__main__":
    file_path = "data/manuel_san.pdf"  # adaptez le nom si nécessaire
    if not os.path.exists(file_path):
        print(f"Fichier introuvable : {file_path}")
    else:
        index_pdf(file_path)