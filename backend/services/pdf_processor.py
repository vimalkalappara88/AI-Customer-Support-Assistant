
import pymupdf


def extract_pdf_pages(file_bytes: bytes):
    """
    Extract text from a PDF page by page.

    Returns a list containing page number and text.
    """

    pages = []

    with pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    ) as pdf:

        total_pages = pdf.page_count

        for page_index in range(total_pages):

            page = pdf.load_page(page_index)

            text = page.get_text("text")

            if text and text.strip():

                pages.append({
                    "page": page_index + 1,
                    "content": text.strip()
                })

    return pages


def get_pdf_page_count(file_bytes: bytes):

    with pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    ) as pdf:

        return pdf.page_count
