# RAG Project

Professional Retrieval-Augmented Generation application developed with Python 3.11.8.

## Description

This project is a professional RAG application that allows users to upload PDF documents and ask questions based on their content.

The system loads documents, splits them into chunks, generates embeddings, stores them in a ChromaDB vector database, retrieves relevant passages, and uses a Groq LLM to generate contextual answers.

## Features

- PDF document upload from the Streamlit interface
- Text chunking with configurable chunk size and overlap
- Multilingual embeddings using HuggingFace
- Vector storage with ChromaDB
- Retrieval of relevant document passages
- Answer generation with Groq LLM
- Conversation memory
- Source display for retrieved passages
- Agentic RAG mode with dynamic choice between direct response and document-based retrieval

## Technologies

- Python 3.11.8
- Streamlit
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Groq API
- PyMuPDF

## Project Structure

```text
RAG-Project/
│
├── app.py
├── rag_engine.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── documents/
├── chroma_sessions/
└── venv/
__________________________________________

Installation

Create and activate a virtual environment:

py -3.11 -m venv venv
venv\Scripts\activate

_______________________________________________________________

Install dependencies:

pip install -r requirements.txt
_______________________________________________________

Create a .env file based on .env.example:

GROQ_API_KEY=your_groq_api_key_here
___________________________________________________
Run the application:

streamlit run app.py

_______________________________________________________
Usage
Upload a PDF document.
Click on “Créer / Mettre à jour la base vectorielle”.
Ask questions about the document.
Check the retrieved sources.