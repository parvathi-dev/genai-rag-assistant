# GenAI RAG Assistant

## Overview

This project is a Production-Style GenAI Assistant built using:

- FastAPI
- Streamlit
- ChromaDB
- LangGraph

The application uses Retrieval-Augmented Generation (RAG) to answer questions from uploaded knowledge base documents.

---

# Features

- Upload CSV/TXT knowledge base documents
- Store documents in ChromaDB vector database
- Semantic document retrieval
- LangGraph workflow orchestration
- FastAPI backend
- Streamlit frontend
- RAG-based response generation

---

# Tech Stack

- Python
- FastAPI
- Streamlit
- ChromaDB
- LangGraph
- Pandas

---

# RAG Workflow

1. Upload documents
2. Store documents in vector database
3. User asks question
4. Semantic search retrieves relevant chunks
5. Response generated from retrieved context

---

# How to Run

## Install Requirements

```bash
pip install -r requirements.txt
```

## Run Application

```bash
python -m streamlit run restaurant_demo.py
```

---

# Example Questions

- How do I reset password?
- What is refund policy?
- How can I contact support?

---

# Project Structure

project/
│
├── restaurant_demo.py
├── requirements.txt
├── docs.csv
└── README.md