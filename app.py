import streamlit as st

from src.document_loader import load_documents
from src.chunking import split_documents
from src.vector_store import build_faiss_index, load_faiss_index


DATA_FOLDER = "data/raw_docs"
INDEX_PATH = "vectorstore/faiss_index"


st.set_page_config(
    page_title="RAG-Based Knowledge Distillation Platform",
    layout="wide"
)

st.title("RAG-Based Knowledge Distillation Platform")
st.write("Phase 1: FAISS-based document indexing and semantic retrieval")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None


st.header("1. Build FAISS Index")

if st.button("Build Index from Documents"):
    try:
        documents = load_documents(DATA_FOLDER)

        if not documents:
            st.warning("No PDF or TXT documents found in data/raw_docs.")
        else:
            chunks = split_documents(documents)
            vectorstore = build_faiss_index(chunks, INDEX_PATH)

            st.session_state.vectorstore = vectorstore

            st.success(f"FAISS index built successfully.")
            st.write(f"Documents loaded: {len(documents)}")
            st.write(f"Chunks created: {len(chunks)}")

    except Exception as e:
        st.error(f"Error while building index: {e}")


st.header("2. Ask a Question")

question = st.text_input("Enter a question about your documents:")

if question:
    try:
        if st.session_state.vectorstore is None:
            st.session_state.vectorstore = load_faiss_index(INDEX_PATH)

        retrieved_docs = st.session_state.vectorstore.similarity_search(
            question,
            k=3
        )

        st.subheader("Retrieved Context")

        for i, doc in enumerate(retrieved_docs, start=1):
            with st.expander(f"Retrieved Chunk {i}"):
                st.write(doc.page_content)
                st.caption(f"Source: {doc.metadata}")

    except Exception as e:
        st.error(f"Error while retrieving context: {e}")