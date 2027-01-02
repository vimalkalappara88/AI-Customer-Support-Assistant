
import hashlib

from backend.services.pdf_processor import extract_pdf_pages
from backend.services.chunking import create_document_chunks
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_store import VectorStore


class IngestionService:

    def __init__(self):

        self.embedding_service = EmbeddingService()

        self.vector_store = VectorStore()

    def ingest_pdf(
        self,
        file_bytes,
        filename,
        category
    ):

        document_id = hashlib.sha256(
            file_bytes
        ).hexdigest()

        # Step 1: Extract PDF pages
        pages = extract_pdf_pages(file_bytes)

        if not pages:
            return {
                "status": "failed",
                "message": "No readable PDF text found.",
                "chunks": 0
            }

        # Step 2: Split into chunks
        chunks = create_document_chunks(pages)

        if not chunks:
            return {
                "status": "failed",
                "message": "No document chunks created.",
                "chunks": 0
            }

        # Step 3: Generate embeddings
        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        embeddings = self.embedding_service.generate_embeddings(
            texts,
            batch_size=32
        )

        # Step 4: Store in ChromaDB in batches
        stored = self.vector_store.upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            document_id=document_id,
            filename=filename,
            category=category
        )

        return {
            "status": "success",
            "document_id": document_id,
            "filename": filename,
            "total_pages": len(pages),
            "total_chunks": stored
        }
