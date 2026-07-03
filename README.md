# RAG-Based Customer Support Assistant

## NovaTech Solutions — AI-Powered Support with LangGraph & HITL

A production-style Retrieval-Augmented Generation (RAG) system that processes PDF knowledge bases, retrieves relevant information using embeddings, answers user queries contextually, uses graph-based workflow orchestration, routes responses based on intent, and supports Human-in-the-Loop (HITL) escalation.

---

## Features

- **PDF Knowledge Base Processing** — Upload any PDF and the system converts it into a searchable vector database
- **Intelligent Retrieval** — ChromaDB-powered similarity search finds the most relevant information for each query
- **Natural Language Responses** — Google Gemini generates accurate, contextually grounded answers
- **Intent-Based Routing** — Queries are classified and routed through appropriate processing paths
- **Human Escalation (HITL)** — Automatic escalation for complaints, low-confidence answers, and edge cases
- **Interactive Web UI** — Streamlit-based chat interface with real-time diagnostics

---

## System Architecture

```
User (Streamlit UI)
    │
    ▼
┌────────────────────────────────────┐
│    LangGraph Workflow Engine       │
│                                    │
│  Intent → Router → RAG/General/HITL│
│                                    │
│  Nodes: classify_intent            │
│         retrieve_context           │
│         generate_response          │
│         evaluate_confidence        │
│         escalate_to_human          │
│         format_output              │
└────────────────────────────────────┘
    │                    │
    ▼                    ▼
ChromaDB          Google Gemini
(Vector Store)    (LLM Engine)
```

---

## Tech Stack

| Component      | Technology                   | Purpose                                                        |
| -------------- | ---------------------------- | -------------------------------------------------------------- |
| LLM            | Google Gemini 2.0 Flash      | Intent classification, response generation, confidence scoring |
| Embeddings     | HuggingFace all-MiniLM-L6-v2 | Local, free text-to-vector conversion                          |
| Vector DB      | ChromaDB                     | Persistent storage and similarity search                       |
| Workflow       | LangGraph                    | Graph-based workflow orchestration                             |
| Framework      | LangChain                    | LLM integration and document processing                        |
| Frontend       | Streamlit                    | Web-based chat interface                                       |
| PDF Processing | PyPDF                        | Document text extraction                                       |

---

## Project Structure

```
RAG Assistant/
├── app.py                    # Streamlit web application (entry point)
├── config.py                 # Centralized configuration
├── document_processor.py     # PDF → chunks → embeddings → ChromaDB
├── retriever.py              # Similarity search & context formatting
├── llm_engine.py             # Gemini LLM with prompt templates
├── graph_workflow.py         # LangGraph workflow (nodes, edges, routing)
├── create_sample_kb.py       # Sample knowledge base PDF generator
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── knowledge_base/
│   └── customer_support_kb.pdf
├── chroma_db/                # Persisted vector embeddings
└── docs/
    ├── HLD.md                # High-Level Design document
    ├── LLD.md                # Low-Level Design document
    └── Technical_Documentation.md
```

---

## Quick Start

### Prerequisites
- Python 3.10 or higher
- Google API Key (free from https://aistudio.google.com/apikey)

### Installation

```bash
# 1. Navigate to project directory
cd "RAG Assistant"

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
copy .env.example .env
# Edit .env and add your GOOGLE_API_KEY

# 5. Generate sample knowledge base
python create_sample_kb.py

# 6. Launch the application
streamlit run app.py
```

### Docker Setup

```bash
# 1. Create a .env file with your Gemini key
copy .env.example .env
# Edit .env and set GOOGLE_API_KEY

# 2. Build the image
docker compose build

# 3. Start the app
docker compose up

# 4. Open the app in your browser
# http://localhost:8501
```

What the container does:

1. Installs Python dependencies from `requirements.txt`
2. Generates `knowledge_base/customer_support_kb.pdf` if it is missing
3. Starts Streamlit on port `8501`
4. Persists ChromaDB data through the `chroma_db` volume

### Usage

1. Open the Streamlit app in your browser (usually http://localhost:8501)
2. Click **"Load Default KB"** in the sidebar to initialize the knowledge base
3. Start chatting! Ask questions about NovaTech products, billing, or technical issues
4. Watch the sidebar for real-time diagnostics (intent, confidence, sources)
5. Try triggering escalation with "I want to speak to a manager"

---

## Sample Queries

| Query | What Happens |
|-------|-------------|
| "What is your return policy?" | RAG retrieves refund policy → Gemini generates grounded answer |
| "How do I reset my password?" | RAG retrieves account management section → step-by-step instructions |
| "Hello!" | General handler responds with greeting (no retrieval needed) |
| "I want to speak to a manager" | Immediate HITL escalation → human agent panel |
| "This service is terrible" | Complaint detected → HITL escalation with empathy message |
| "Tell me about NovaDrive" | RAG retrieves product info → detailed feature description |

---

## Documentation

- [High-Level Design (HLD)](docs/HLD.pdf) — System architecture, component descriptions, technology choices
- [Low-Level Design (LLD)](docs/LLD.pdf) — Module specifications, data structures, workflow design, error handling
- [Technical Documentation](docs/Technical_Documentation.pdf) — Design decisions, trade-offs, testing strategy

---

## License

This project was developed as part of an academic internship project.
