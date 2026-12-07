# Campusbot – A RAG-Based College Chatbot

A Retrieval-Augmented Generation (RAG) chatbot designed for colleges and universities to answer student queries about **Admissions, Fee Structure, Faculty Directory, Campus Placements, and Fests & Events**.

The system uses **Hybrid Search (ChromaDB + BM25)** to retrieve relevant information and generate accurate, context-grounded answers with official source citations.

## Features

- **RAG-Based Question Answering:** Answers student queries using college-specific documents.
- **Hybrid Search:** Combines dense vector search using ChromaDB with BM25 keyword search.
- **Source Citations:** Provides references to the documents used to generate answers.
- **Web Crawling:** Extracts information from official college websites.
- **PDF Extraction:** Processes college PDFs, including fee structures, brochures, and notices.
- **Custom Knowledge Base:** Supports custom Markdown and text documents.
- **Demo Mode:** Includes sample college documents for testing.
- **Multiple LLM Providers:** Supports Google Gemini, OpenAI, and Ollama.

## Project Structure

```text
college-rag-chatbot/
│
├── .env.example          # Environment configuration template
├── .gitignore            # Files excluded from Git
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
├── config.py             # Configuration and settings loader
├── sources.json          # Official college website URLs and PDF settings
├── ingest.py             # Web crawler, PDF extractor and index builder
├── rag_bot.py            # Hybrid search and RAG answer generation
├── app.py                # Streamlit chatbot interface
│
└── data/
    ├── raw_docs/         # Extracted documents from college websites
    ├── custom_docs/      # Custom Markdown and text documents
    ├── demo_docs/        # Sample college documents for demo mode
    └── pdfs/             # Official college PDF documents
```

## Technologies