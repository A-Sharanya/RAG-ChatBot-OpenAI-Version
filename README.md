# RAG Chatbot using OpenAI

A simple Retrieval-Augmented Generation (RAG) chatbot built using Python, Streamlit, LangChain, FAISS, and OpenAI.

Users can upload PDF documents and ask questions based on the uploaded document content.

---

# Features

- Upload PDF documents
- Extract text from PDFs
- Split text into chunks
- Generate embeddings using OpenAI
- Store embeddings in FAISS vector database
- Ask questions about uploaded PDFs
- Context-aware AI responses using GPT-4o-mini

---

# Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- OpenAI API
- pdfplumber

---

# Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/rag-chatbot.git
```

---

## Go Into Project Folder

```bash
cd rag-chatbot
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

---

## Activate Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# OpenAI API Key Setup

Create an API key from:

https://platform.openai.com/

Then set the API key in terminal.

### PowerShell

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

---

# Run the Project

```bash
streamlit run ragchatbot.py
```

Then open:

```text
http://localhost:8501
```

---

# Project Structure

```text
rag-chatbot/
│
├── ragchatbot.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Example Workflow

1. Upload PDF
2. Text extracted from PDF
3. Text converted into chunks
4. Embeddings generated using OpenAI
5. Relevant chunks retrieved using FAISS
6. GPT-4o-mini generates final answer

---
