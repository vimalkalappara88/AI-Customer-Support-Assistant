
import chromadb


class VectorStore:

    def __init__(
        self,
        path="./data/chroma_db",
        collection_name="enterprise_knowledge"
    ):

        self.client = chromadb.PersistentClient(
            path=path
        )

        self.collection = (
            self.client.get_or_create_collection(
                name=collection_name
            )
        )

    def upsert_chunks(
        self,
        chunks,
        embeddings,
        document_id,
        filename,
        category,
        batch_size=100
    ):

        if not chunks:
            return 0

        total = len(chunks)

        for start in range(0, total, batch_size):

            end = min(
                start + batch_size,
                total
            )

            batch_chunks = chunks[start:end]

            batch_embeddings = embeddings[start:end]

            ids = []
            documents = []
            metadatas = []

            for index, chunk in enumerate(batch_chunks):

                ids.append(
                    f"{document_id}_{chunk['page']}_"
                    f"{chunk['chunk_index']}"
                )

                documents.append(chunk["content"])

                metadatas.append({
                    "document_id": document_id,
                    "source": filename,
                    "category": category,
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"]
                })

            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=batch_embeddings,
                metadatas=metadatas
            )

        return total

    def count(self):

        return self.collection.count()

    def get_collection(self):

        return self.collection
