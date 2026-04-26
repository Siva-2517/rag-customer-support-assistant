"""
Configuration Module for RAG Customer Support Assistant
========================================================
Centralizes all tunable parameters, model choices, and system settings.
Each setting is documented with reasoning behind the chosen defaults.
"""

import os
from dotenv import load_dotenv

# Pull in environment variables from .env file
load_dotenv()

# -----------------------------------------------
# API Keys & Credentials
# -----------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# -----------------------------------------------
# Document Processing Settings
# -----------------------------------------------
# Chunk size of 1000 characters balances between having enough context
# for meaningful answers and keeping chunks small enough for precise retrieval.
CHUNK_SIZE = 1000

# Overlap of 200 characters ensures that sentences split at chunk boundaries
# are still captured in at least one chunk, preventing information loss.
CHUNK_OVERLAP = 200

# -----------------------------------------------
# Embedding Model Configuration
# -----------------------------------------------
# Using all-MiniLM-L6-v2: lightweight (80MB), fast, and produces good
# quality 384-dimensional embeddings. Runs entirely locally — no API cost.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384

# -----------------------------------------------
# Vector Store Settings
# -----------------------------------------------
# ChromaDB collection name for our knowledge base
CHROMA_COLLECTION_NAME = "customer_support_docs"

# Persist directory so embeddings survive across restarts
CHROMA_PERSIST_DIR = "./chroma_db"

# Number of top similar chunks to retrieve for each query
RETRIEVAL_TOP_K = 4

# Minimum similarity score (0 to 1) — chunks below this are discarded
SIMILARITY_THRESHOLD = 0.05

# -----------------------------------------------
# LLM Configuration
# -----------------------------------------------
# Gemini 2.0 Flash is free-tier, fast, and capable enough for support tasks
LLM_MODEL_NAME = "gemini-2.5-flash"

# Temperature controls randomness: 0.1 gives consistent, factual answers
# which is ideal for customer support (we don't want creative responses)
LLM_TEMPERATURE = 0.1

# Maximum tokens in the generated response
LLM_MAX_TOKENS = 1024

# -----------------------------------------------
# Workflow & Routing Configuration
# -----------------------------------------------
# Confidence threshold: below this score, the system escalates to a human
CONFIDENCE_THRESHOLD = 0.5

# Supported intent categories for routing
INTENT_CATEGORIES = [
    "product_inquiry",      # Questions about products/features
    "technical_support",    # Troubleshooting and how-to
    "billing",              # Payment, subscription, refund queries
    "complaint",            # Negative feedback, issues with service
    "general",              # Greetings, off-topic, casual chat
    "escalation",           # Explicit request for human agent
]

# Intents that skip RAG and go straight to human escalation
ESCALATION_INTENTS = ["complaint", "escalation"]

# -----------------------------------------------
# Streamlit UI Settings
# -----------------------------------------------
APP_TITLE = "NovaTech Support Assistant"
APP_ICON = "🤖"
COMPANY_NAME = "NovaTech Solutions"
