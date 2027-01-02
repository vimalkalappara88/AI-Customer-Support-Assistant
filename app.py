import streamlit as st
import chromadb
import torch
import hashlib
import re

from io import BytesIO
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# --------------------------------------------------
# 1. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Customer Support Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Customer Support Assistant")
st.write(
    "Upload your customer support PDF documents "
    "and ask questions about their contents."
)


# --------------------------------------------------
# 2. Load AI models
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

    return embedding_model, tokenizer, model


# --------------------------------------------------
# 3. Create ChromaDB collection
# --------------------------------------------------

@st.cache_resource
def create_database():

    client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="customer_support_pdf_policies"
    )

    return collection


# --------------------------------------------------
# 4. Extract text from PDF
# --------------------------------------------------

def extract_text_from_pdf(pdf_file):

    pdf_reader = PdfReader(
        BytesIO(pdf_file.getvalue())
    )

    pages = []

    for page_number, page in enumerate(
        pdf_reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "content": text
            })

    return pages


# --------------------------------------------------
# 5. Split text into chunks
# --------------------------------------------------

def split_text_into_chunks(
    text,
    chunk_size=500,
    overlap=100
):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# 6. Process and store uploaded PDF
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
            "category": category
    })

            all_ids.append(
                f"{file_hash}_{page['page']}_{chunk_index}"
            )

    if not all_chunks:
        return 0, "No text chunks could be created."

    embeddings = embedding_model.encode(
        all_chunks
    ).tolist()

    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadata
    )

    return len(all_chunks), None







# --------------------------------------------------
# 7. Retrieve relevant PDF content
# --------------------------------------------------

def retrieve_context(
    question,
    embedding_model,
    collection,
    category=None
):

    if collection.count() == 0:
        return []

    query_embedding = embedding_model.encode(
        [question]
    ).tolist()

    query_arguments = {
        "query_embeddings": query_embedding,
        "n_results": min(3, collection.count())
    }

    # Search only within the requested category
    if category:
        query_arguments["where"] = {
            "category": category
        }

    results = collection.query(**query_arguments)

    if not results["documents"] or not results["documents"][0]:
        return []

    context = []

    for document, distance, metadata in zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0]
    ):

        context.append({
            "content": document,
            "distance": distance,
            "source": metadata["source"],
            "page": metadata["page"],
            "category": metadata["category"]
        })

    return context



# --------------------------------------------------
# 8. Generate answer using FLAN-T5
# --------------------------------------------------

def generate_answer(
    question,
    context,
    tokenizer,
    model
):

    if not context:
        return "I couldn't find a policy that answers this question."

    # Combine retrieved PDF content
    context_text = " ".join(
        item["content"] for item in context
    )

    # Split the retrieved text into sentences
    sentences = re.split(
        r'(?<=[.!?])\s+',
        context_text
    )

    # Remove common words that do not help matching
    stop_words = {
        "what", "is", "the", "a", "an",
        "how", "long", "can", "i", "do",
        "you", "your", "does", "are",
        "within", "of", "for", "to",
        "and", "my", "me", "this"
    }

    question_words = {
        word.lower()
        for word in re.findall(r"\w+", question)
        if word.lower() not in stop_words
    }

    best_sentence = ""
    best_score = 0

    # Find the sentence matching the question
    for sentence in sentences:

        sentence_words = {
            word.lower().rstrip("s")
            for word in re.findall(r"\w+", sentence)
        }

        normalized_question = {
            word.rstrip("s")
            for word in question_words
        }

        score = len(
            normalized_question.intersection(
                sentence_words
            )
        )

        if score > best_score:
            best_score = score
            best_sentence = sentence.strip()

    if best_score == 0:
        return (
            "I couldn't find a policy that answers this question."
        )

    return best_sentence

# --------------------------------------------------
# 9. Initialize application
# --------------------------------------------------

try:

    with st.spinner(
        "Loading AI models and database..."
    ):

        embedding_model, tokenizer, model = load_models()

        collection = create_database()

    st.success("AI assistant is ready!")

except Exception as error:

    st.error(
        f"Could not initialize the AI assistant: {error}"
    )

    st.stop()



# --------------------------------------------------
# 10. PDF upload section
# --------------------------------------------------

st.subheader("📄 Upload customer support policies")

# User selects the category
upload_category = st.selectbox(
    "Select document category",
    [
        "Customer Policy",
        "Resume / CV",
        "Technical Documentation",
        "Other Documents"
    ]
)

# Convert category into a consistent database value
category_value = upload_category.lower().replace(
    " / ", "_"
).replace(" ", "_")

uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

# Track processed PDFs and their categories
if "processed_pdf_hashes" not in st.session_state:
    st.session_state.processed_pdf_hashes = set()

if uploaded_files:

    for pdf_file in uploaded_files:

        file_hash = hashlib.sha256(
            pdf_file.getvalue()
        ).hexdigest()

        # Same file can be processed under a different category
        processing_key = f"{file_hash}_{category_value}"

        if processing_key in st.session_state.processed_pdf_hashes:
            continue

        with st.spinner(f"Processing {pdf_file.name}..."):

            try:
                chunk_count, error_message = process_pdf(
                    pdf_file,
                    embedding_model,
                    collection,
                    category_value
                )

                if error_message:
                    st.warning(
                        f"{pdf_file.name}: {error_message}"
                    )
                else:
                    st.session_state.processed_pdf_hashes.add(
                        processing_key
                    )

                    st.success(
                        f"{pdf_file.name}: "
                        f"{chunk_count} chunks processed "
                        f"under {upload_category}."
                    )

            except Exception as error:
                st.error(
                    f"Error processing {pdf_file.name}: {error}"
                )

st.caption(
    f"Knowledge base contains {collection.count()} text chunks."
)


# --------------------------------------------------
# 11. Display database information
# --------------------------------------------------

st.caption(
    f"Knowledge base contains "
    f"{collection.count()} text chunks."
)
# --------------------------------------------------
# 11A. Verify uploaded document categories
# --------------------------------------------------

with st.expander("🔍 Verify stored document categories"):

    all_records = collection.get(
        include=["documents", "metadatas"]
    )

    if not all_records["documents"]:

        st.info("No documents have been uploaded yet.")

    else:

        for metadata, document in zip(
            all_records["metadatas"],
            all_records["documents"]
        ):

            st.write("**Source:**", metadata.get("source"))

            st.write(
                "**Category:**",
                metadata.get("category")
            )

            st.write(
                "**Page:**",
                metadata.get("page")
            )

            st.write(
                "**Text preview:**",
                document[:150]
            )

            st.divider()


# --------------------------------------------------
# 12. Chat interface
# --------------------------------------------------


st.subheader("💬 Ask your question")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message.get("sources"):
            st.caption(
                "Sources: " + ", ".join(message["sources"])
            )

# Select document category
chat_category = st.selectbox(
    "Search within document category",
    [
        "All Categories",
        "Customer Policy",
        "Resume / CV",
        "Technical Documentation",
        "Other Documents"
    ]
)

if chat_category == "All Categories":
    selected_category = None
else:
    selected_category = chat_category.lower().replace(
        " / ", "_"
    ).replace(" ", "_")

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
                category=selected_category
            )

            if (
                not context
                or context[0]["distance"] > 1.5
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
                    item["source"]
                    + " (page "
                    + str(item["page"])
                    + ")"
                    for item in context
                ))

                with st.expander("View retrieved documents"):

                    for item in context:

                        st.write("**Source:** " + item["source"])
                        st.write("**Page:** " + str(item["page"]))
                        st.write("**Retrieved text:** " + item["content"])
                        st.write(
                            "**Distance:** "
                            + str(round(item["distance"], 4))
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
