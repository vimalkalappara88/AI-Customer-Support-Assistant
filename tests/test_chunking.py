
from backend.services.chunking import split_text_into_chunks


def test_chunking():

    # Create sample text containing 5000 characters
    text = "A" * 5000

    # Split the text into chunks
    chunks = split_text_into_chunks(
        text,
        chunk_size=1200,
        overlap=200
    )

    # Verify multiple chunks were created
    assert len(chunks) > 1

    # Verify no chunk exceeds 1200 characters
    assert all(len(chunk) <= 1200 for chunk in chunks)


def test_empty_text():

    chunks = split_text_into_chunks("")

    assert chunks == []
