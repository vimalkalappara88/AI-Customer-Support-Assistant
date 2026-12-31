
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

st.set_page_config(
    page_title="AI Customer Support Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Customer Support Assistant")
st.write("Ask questions about our customer support policies.")

# Load models once
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return embedding_model, tokenizer, model

# Create policy database
@st.cache_resource
@st.cache_resource
def create_database(_embedding_model):
    client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="customer_support_policies"
    )

    policies = [
        "Refund policy: Customers receive their refund within 3 to 5 business days after the refund is processed.",
        "Damaged product policy: If a customer receives a damaged product, they are eligible for a free replacement.",
        "Return policy: Customers can return products within 30 days from the date of delivery.",
        "Order cancellation policy: Customers can cancel their orders before the orders are shipped.",
        "Customer support contact: Customers can contact support@example.com for assistance.",
        "Delivery policy: Standard delivery takes 5 to 7 business days.",
        "Refund payment method: Refunds are credited to the original payment method."
    ]

    embeddings = _embedding_model.encode(policies).tolist()

    collection.upsert(
        ids=[f"policy_{i}" for i in range(len(policies))],
        documents=policies,
        embeddings=embeddings,
        metadatas=[
            {"source": "customer_support_policy", "page": 1}
            for _ in policies
        ]
    )

    return collection

# Retrieve relevant policies
def retrieve_context(question, embedding_model, collection):
    query_embedding = embedding_model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    if not results["documents"] or not results["documents"][0]:
        return []

    return [
        {
            "content": document,
            "distance": distance,
            "source": metadata["source"],
            "page": metadata["page"]
        }
        for document, distance, metadata in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0]
        )
    ]

# Generate answer using FLAN-T5
def generate_answer(question, context, tokenizer, model):
    context_text = "\n".join(
        item["content"] for item in context
    )

    prompt = f"""
    You are a helpful customer support assistant.

    Answer the customer's question using only the information
    provided in the context.

    Give a complete and clear answer in one or two sentences.
    Do not answer with only yes or no.

    If the context does not contain the answer, say:
    I couldn't find a policy that answers this question

    Context:
    {context_text}

    Question: {question}
    Answer:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=4,
            do_sample=False
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

# Initialize application
try:
    with st.spinner("Loading AI models and policies..."):
        embedding_model, tokenizer, model = load_models()
        collection = create_database(embedding_model)

    st.success("AI assistant is ready!")

except Exception as error:
    st.error(f"Could not initialize the AI assistant: {error}")
    st.stop()

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask your question here...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching policies and generating answer..."):
            context = retrieve_context(
                question,
                embedding_model,
                collection
            )

            # Initial relevance filter; tune using test questions.
            if not context or context[0]["distance"] > 1.0:
                answer = (
                    "I couldn't find a policy that answers this question."
                )
                sources = []
            else:
                answer = generate_answer(
                    question,
                    context,
                    tokenizer,
                    model
                )

                sources = list({
                    item["source"] for item in context
                })

            st.write(answer)

            if sources:
                st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
