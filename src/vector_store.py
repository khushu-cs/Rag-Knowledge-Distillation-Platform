from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings():
    """
    Load sentence-transformer embeddings.
    """
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def build_faiss_index(chunks, index_path: str = "vectorstore/faiss_index"):
    """
    Build and save a FAISS vector index from document chunks.
    """
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_path)

    return vectorstore


def load_faiss_index(index_path: str = "vectorstore/faiss_index"):
    """
    Load a saved FAISS vector index.
    """
    embeddings = get_embeddings()

    vectorstore = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore