
def split_text_into_chunks(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200
):
    """
    Split text into character-based chunks.

    Overlap helps retain context at chunk boundaries.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size"
        )

    chunks = []

    start = 0

    while start < len(text):

        end = min(
            start + chunk_size,
            len(text)
        )

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def create_document_chunks(pages):

    all_chunks = []

    for page in pages:

        chunks = split_text_into_chunks(
            page["content"]
        )

        for chunk_index, chunk in enumerate(chunks):

            all_chunks.append({
                "content": chunk,
                "page": page["page"],
                "chunk_index": chunk_index
            })

    return all_chunks
