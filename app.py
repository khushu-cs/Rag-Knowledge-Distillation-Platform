import streamlit as st
from src.document_loader import extract_text_from_pdf


st.set_page_config(
    page_title="RAG Knowledge Distillation Platform",
    layout="wide"
)

st.title("RAG Knowledge Distillation Platform")

st.write(
    "Upload a PDF document. The app will extract text from it and later use it for retrieval and question answering."
)

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file is not None:
    st.success(f"Uploaded file: {uploaded_file.name}")

    with st.spinner("Extracting text from PDF..."):
        extracted_text = extract_text_from_pdf(uploaded_file)

    st.subheader("Extracted Text Preview")

    if extracted_text.strip():
        st.write(f"Total characters extracted: {len(extracted_text)}")
        st.text_area("PDF Text", extracted_text[:3000], height=400)
    else:
        st.warning("No text could be extracted from this PDF.")