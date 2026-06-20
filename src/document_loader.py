from pypdf import PdfReader


def extract_text_from_pdf(uploaded_file):
    """
    Extract text from an uploaded PDF file.
    """
    reader = PdfReader(uploaded_file)

    text = ""

    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()

        if page_text:
            text += f"\n\n--- Page {page_num + 1} ---\n"
            text += page_text

    return text