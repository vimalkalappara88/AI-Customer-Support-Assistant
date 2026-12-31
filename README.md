# AI Customer Support Assistant

An AI-powered customer support chatbot built using Python, Retrieval-Augmented Generation (RAG), ChromaDB, Hugging Face Transformers and Streamlit.

## Features
- Ask questions about customer support policies.
- Retrieve relevant information using semantic search.
- Generate answers using the FLAN-T5 language model.
- Display relevant policy sources.
- Reject questions when supporting information is unavailable.

## Technology Stack
- Python
- Streamlit
- Hugging Face Transformers
- FLAN-T5
- Sentence Transformers
- ChromaDB
- Retrieval-Augmented Generation (RAG)

## Project Architecture

1. Customer submits a question.
2. The question is converted into an embedding.
3. ChromaDB retrieves relevant policy documents.
4. Retrieved context is passed to the language model.
5. The chatbot generates a grounded response.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Status

Learning project developed to explore Generative AI, embeddings, vector databases and RAG-based applications.
