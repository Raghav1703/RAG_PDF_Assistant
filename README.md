# RAG-Based Intelligent Document Assistant

A **Retrieval-Augmented Generation (RAG)** application that allows users to upload PDF documents and ask natural language questions based strictly on the document content.

The system combines **semantic search** with **large language models** to provide accurate, grounded answers while minimizing hallucinations.

---

## Features

-  Upload one or multiple PDF documents directly from the UI
-  Semantic search using vector embeddings
-  Retrieval-Augmented Generation (RAG) for grounded answers
-  ChatGPT-style conversational interface
-  Fast inference using Groq (LLaMA 3.1 models)
-  Local FAISS vector database
-  Secure API key handling using environment variables

---

## How It Works (Architecture)

1. User uploads PDF documents via the Streamlit UI  
2. PDFs are converted into text and split into chunks  
3. Each chunk is converted into embeddings  
4. Embeddings are stored in a FAISS vector database  
5. User questions are matched with relevant chunks using similarity search  
6. The retrieved context is passed to the LLM for answer generation  

This approach ensures answers are **document-grounded** and **context-aware**.

---

## Tech Stack

- **Language:** Python  
- **Framework:** LangChain (modern LCEL-based pipeline)  
- **LLM:** Groq (LLaMA 3.1)  
- **Embeddings:** Sentence Transformers  
- **Vector Database:** FAISS  
- **UI:** Streamlit  
