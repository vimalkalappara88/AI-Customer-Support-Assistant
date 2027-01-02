
import streamlit as st
import chromadb
import hashlib
import io
import torch
import re

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Document Assistant")

st.write(
    "Upload PDF documents and ask questions "
    "about their contents."
)


# --------------------------------------------------
# 2. LOAD AI MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    model.eval()

    return embedding_model, tokenizer, model


# --------------------------------------------------
# 3. INITIALIZE CHROMADB
# --------------------------------------------------

@st.cache_resource
def create_database():

    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    collection = client.get_or_create_collection(
        name="customer_support_documents"
    )

    return collection

# --------------------------------------------------
# DOCUMENT CATEGORY NORMALIZATION
# --------------------------------------------------

def normalize_category(category):

    category = category.lower()

    category = category.replace("/", "_")

    category = category.replace(" ", "_")

    while "__" in category:
        category = category.replace("__", "_")

    return category.strip("_")
# --------------------------------------------------
# 4. EXTRACT PDF TEXT PAGE BY PAGE
# --------------------------------------------------

def extract_text_from_pdf(pdf_file):

    pages = []

    file_bytes = pdf_file.getvalue()

    reader = PdfReader(io.BytesIO(file_bytes))

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        text = " ".join(text.split())

        if text.strip():

            pages.append({
                "page": page_number,
                "content": text
            })

    return pages


# --------------------------------------------------
# 5. SPLIT TEXT INTO OVERLAPPING CHUNKS
# --------------------------------------------------

def split_text_into_chunks(
    text,
    chunk_size=1200,
    overlap=200
):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# --------------------------------------------------
# 6. PROCESS PDF AND STORE IN CHROMADB
# --------------------------------------------------

def process_pdf(
    pdf_file,
    embedding_model,
    collection,
    category
):

    file_bytes = pdf_file.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()[:16]

    # Include category in ID to avoid collisions
    # when the same file is uploaded in another category.

    category_key = normalize_category(category)

    pages = extract_text_from_pdf(pdf_file)

    if not pages:

        return 0, "No readable text found in this PDF."

    all_chunks = []

    all_metadata = []

    all_ids = []

    for page in pages:

        chunks = split_text_into_chunks(
            page["content"]
        )

        for chunk_index, chunk in enumerate(chunks):

            all_chunks.append(chunk)

            all_metadata.append({
                "source": pdf_file.name,
                "page": page["page"],
                "category": category_key
            })

            all_ids.append(
                f"{file_hash}_{category_key}_"
                f"{page['page']}_{chunk_index}"
            )

    if not all_chunks:

        return 0, "No text chunks could be created."
    # Remove older chunks for this file before reprocessing.
    collection.delete(
        where={
            "source": pdf_file.name
        }
    )

    # Process embeddings in smaller batches.

    batch_size = 32

    database_batch_size = 100

    total_chunks = len(all_chunks)

    for start in range(
        0,
        total_chunks,
        database_batch_size
    ):

        end = min(
            start + database_batch_size,
            total_chunks
        )

        batch_chunks = all_chunks[start:end]

        batch_metadata = all_metadata[start:end]

        batch_ids = all_ids[start:end]

        embeddings = embedding_model.encode(
            batch_chunks,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        ).tolist()

        collection.upsert(
            ids=batch_ids,
            documents=batch_chunks,
            embeddings=embeddings,
            metadatas=batch_metadata
        )

    return total_chunks, None


# --------------------------------------------------
# 7. RETRIEVE RELEVANT DOCUMENT INFORMATION
# --------------------------------------------------


def retrieve_context(
    question,
    embedding_model,
    collection,
    category=None,
    top_k=8
):
    query_embedding = embedding_model.encode(
        [question]
    ).tolist()

    where_filter = None

    if category:
        where_filter = {
            "category": category
        }

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    context = []

    if not results["documents"]:
        return context

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        context.append({
            "content": document,
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", 0),
            "category": metadata.get("category", "other"),
            "distance": float(distance)
        })

    # Prioritise profile summary for experience questions
    question_lower = question.lower()

    if any(word in question_lower for word in [
        "experience",
        "years",
        "how long"
    ]):
        context.sort(
            key=lambda item: (
                0 if "profile summary" in
                item["content"].lower() else 1,
                item["distance"]
            )
        )

    return context


# --------------------------------------------------
# 8. GENERATE ANSWER USING FLAN-T5
# --------------------------------------------------

def generate_answer(
    question,
    context,
    tokenizer,
    model
):

    if not context:
        return "I couldn't find relevant information in the uploaded documents."

    context_text = "\n\n".join(
        item["content"] for item in context
    )
    # Direct extraction for experience questions
    question_lower = question.lower()

    if any(keyword in question_lower for keyword in [
        "experience",
        "years of experience",
        "how long"
    ]):

        match = re.search(
            r'(\d+\+?\s+years?\s+of\s+experience)',
            context_text,
            re.IGNORECASE
        )

        if match:
            return (
                "According to the uploaded CV, "
                "the developer has "
                + match.group(1)
                + "."
            )

    prompt = f"""
You are an accurate document assistant.

Answer the user's question using only the
information provided in the document context.

Instructions:
1. Read the entire context carefully.
2. Identify all information relevant to the question.
3. For experience questions, look for phrases such as
   "years of experience" in the profile summary.
4. For project questions, include project names,
   descriptions and technologies when available.
5. Do not invent information.
6. Give a complete and clear answer.
7. If the information is unavailable, say so.

Document context:
{context_text}

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        num_beams=4,
        do_sample=False
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    return answer


# --------------------------------------------------
# 9. LOAD MODELS AND DATABASE
# --------------------------------------------------

try:

    with st.spinner(
        "Loading AI models and document database..."
    ):

        (
            embedding_model,
            tokenizer,
            model
        ) = load_models()

        collection = create_database()

    st.success("AI assistant is ready!")

except Exception as error:

    st.error(
        f"Could not initialize the application: {error}"
    )

    st.stop()


# --------------------------------------------------
# 10. DOCUMENT UPLOAD SECTION
# --------------------------------------------------

st.header("📄 Upload Documents")

categories = [
    "Customer Policy",
    "Resume / CV",
    "Technical Documentation",
    "Other Documents"
]

upload_category = st.selectbox(
    "Select document category",
    categories,
    key="upload_category"
)

uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process uploaded documents"):

    if not uploaded_files:

        st.warning("Please upload at least one PDF.")

    else:

        for pdf_file in uploaded_files:

            with st.spinner(
                f"Processing {pdf_file.name}..."
            ):

                try:

                    chunks_processed, error = process_pdf(
                        pdf_file,
                        embedding_model,
                        collection,
                        upload_category
                    )

                    if error:

                        st.error(
                            f"{pdf_file.name}: {error}"
                        )

                    else:

                        st.success(
                            f"{pdf_file.name}: "
                            f"{chunks_processed} chunks processed."
                        )

                except Exception as error:

                    st.error(
                        f"Error processing {pdf_file.name}: {error}"
                    )

st.info(
    f"Knowledge base contains {collection.count()} text chunks."
)


# --------------------------------------------------
# 11. VERIFY STORED DOCUMENTS
# --------------------------------------------------

with st.expander(
    "🔍 Verify stored document categories"
):

    all_records = collection.get(
        include=["metadatas"]
    )

    if all_records["metadatas"]:

        document_summary = {}

        for metadata in all_records["metadatas"]:

            source = metadata.get("source", "Unknown")

            category = metadata.get("category", "other")

            key = (source, category)

            document_summary[key] = (
                document_summary.get(key, 0) + 1
            )

        for (source, category), count in document_summary.items():

            st.write(f"**Source:** {source}")

            st.write(f"**Category:** {category}")

            st.write(f"**Chunks:** {count}")

            st.divider()

    else:

        st.write("No documents have been uploaded yet.")


# --------------------------------------------------
# 12. CHAT INTERFACE
# --------------------------------------------------

st.subheader("💬 Ask your question")

if "messages" not in st.session_state:

    st.session_state.messages = []


# Select search category

chat_category = st.selectbox(
    "Search within document category",
    [
        "All Categories",
        "Customer Policy",
        "Resume / CV",
        "Technical Documentation",
        "Other Documents"
    ],
    key="chat_category"
)
if chat_category == "All Categories":

    selected_category = None

else:

    selected_category = normalize_category(
        chat_category
    )


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if message.get("sources"):

            st.caption(
                "Sources: " +
                ", ".join(message["sources"])
            )


# Accept new question

question = st.chat_input(
    "Ask something about your uploaded documents..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            context = retrieve_context(
                question,
                embedding_model,
                collection,
                category=selected_category,
                top_k=5
            )
            with st.expander("Debug: Retrieved CV information"):

                if context:

                    for item in context:

                        st.write("Source:", item["source"])
                        st.write("Page:", item["page"])
                        st.write("Distance:", round(item["distance"], 4))
                        st.write("Retrieved text:", item["content"])
                        st.divider()

                else:

                    st.warning("No matching document chunks retrieved.")

            # Initial relevance threshold.
            # Tune using actual test questions.

            if (
                not context
                or context[0]["distance"] > 1.8
            ):

                answer = (
                    "I couldn't find relevant information "
                    "in the selected documents."
                )

                sources = []

            else:

                answer = generate_answer(
                    question,
                    context,
                    tokenizer,
                    model
                )

                sources = list(dict.fromkeys(
                    item["source"] +
                    " (page " +
                    str(item["page"]) +
                    ")"
                    for item in context
                ))

                # Show retrieved information

                with st.expander(
                    "View retrieved documents"
                ):

                    for item in context:

                        st.write(
                            "**Source:** " +
                            item["source"]
                        )

                        st.write(
                            "**Category:** " +
                            item["category"]
                        )

                        st.write(
                            "**Page:** " +
                            str(item["page"])
                        )

                        st.write(
                            "**Retrieved text:** " +
                            item["content"]
                        )

                        st.write(
                            "**Distance:** " +
                            str(round(item["distance"], 4))
                        )

                        st.divider()

            st.write(answer)

            if sources:

                st.caption(
                    "Sources: " + ", ".join(sources)
                )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
