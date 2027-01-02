import os

os.makedirs("tests", exist_ok=True)

test_code = '''
import fitz

from backend.services.pdf_processor import (
    extract_pdf_pages,
    get_pdf_page_count
)


def create_sample_pdf():

    pdf = fitz.open()

    page1 = pdf.new_page()
    page1.insert_text((72, 72), "Testing page one")

    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Testing page two")

    pdf_bytes = pdf.tobytes()
    pdf.close()

    return pdf_bytes


def test_pdf_page_count():

    pdf_bytes = create_sample_pdf()

    assert get_pdf_page_count(pdf_bytes) == 2


def test_pdf_text_extraction():

    pdf_bytes = create_sample_pdf()

    pages = extract_pdf_pages(pdf_bytes)

    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert pages[1]["page"] == 2

    assert "Testing page one" in pages[0]["content"]
    assert "Testing page two" in pages[1]["content"]


def test_empty_pdf_page():

    pdf = fitz.open()
    pdf.new_page()

    pdf_bytes = pdf.tobytes()
    pdf.close()

    pages = extract_pdf_pages(pdf_bytes)

    assert pages == []
'''

with open("tests/test_pdf_processor.py", "w") as file:
    file.write(test_code)

print("PDF processor test file created!")
