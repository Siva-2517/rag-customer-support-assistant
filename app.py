"""
Streamlit Application — NovaTech Support Assistant
====================================================
Web-based chat interface for the RAG customer support system.

Features:
  - Interactive chat with message history
  - PDF upload for custom knowledge bases
  - Real-time intent classification display
  - Confidence score visualization
  - HITL escalation panel with human response capability
  - Dark-themed professional UI

The app manages session state for:
  - Chat message history
  - Initialized components (vector store, graph)
  - Escalation queue for human review
"""

import os

# Patch torch.classes before Streamlit's file watcher tries to inspect it.
# Streamlit's watcher calls `m.__path__._path` on every imported module.
# torch.classes has a custom __getattr__ that interprets "__path__" as a C++
# class lookup, causing a RuntimeError.  Setting __path__ on the instance
# makes Python find it in __dict__ first, bypassing __getattr__ entirely.
try:
    import torch
    torch.classes.__path__ = []
except (ImportError, AttributeError):
    pass

import streamlit as st
import shutil
import uuid
import tempfile

from document_processor import DocumentProcessor
from retriever import DocumentRetriever
from llm_engine import LLMEngine
from graph_workflow import build_support_graph, SupportState
import config


# ====================================================
# Page Configuration & Custom Styling
# ====================================================

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a polished, dark-themed look
st.markdown("""
<style>
    /* ---- Global Styling ---- */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* ---- Header ---- */
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }

    .sub-header {
        text-align: center;
        color: #8892b0;
        font-size: 1rem;
        margin-top: -10px;
        margin-bottom: 20px;
    }

    /* ---- Chat Messages ---- */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.06) !important;
        border-radius: 12px !important;
        margin-bottom: 8px !important;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }

    [data-testid="stSidebar"] .stMarkdown h2 {
        color: #a8b2d1;
        font-size: 1.1rem;
    }

    /* ---- Status Cards ---- */
    .status-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 12px 16px;
        margin: 6px 0;
    }

    .status-label {
        color: #8892b0;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 2px;
    }

    .status-value {
        color: #ccd6f6;
        font-size: 1rem;
        font-weight: 600;
    }

    /* ---- Escalation Banner ---- */
    .escalation-banner {
        background: linear-gradient(135deg, #ff6b35 0%, #f7c948 100%);
        color: #1a1a2e;
        padding: 14px 20px;
        border-radius: 10px;
        font-weight: 600;
        margin: 10px 0;
        text-align: center;
    }

    /* ---- Metric Cards ---- */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 12px;
    }

    /* ---- Confidence Bar ---- */
    .confidence-high { color: #64ffda; }
    .confidence-mid { color: #f7c948; }
    .confidence-low { color: #ff6b6b; }

    /* ---- Buttons ---- */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }

    /* ---- File Uploader ---- */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px dashed rgba(102, 126, 234, 0.3);
        border-radius: 10px;
        padding: 10px;
    }

    /* ---- Divider ---- */
    hr {
        border: none;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        margin: 16px 0;
    }
</style>
""", unsafe_allow_html=True)


# ====================================================
# Session State Initialization
# ====================================================

def init_session_state():
    """Set up all session state variables on first load."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "system_ready" not in st.session_state:
        st.session_state.system_ready = False

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    if "graph" not in st.session_state:
        st.session_state.graph = None

    if "processor" not in st.session_state:
        st.session_state.processor = None

    if "escalation_queue" not in st.session_state:
        st.session_state.escalation_queue = []

    if "last_state" not in st.session_state:
        st.session_state.last_state = None

    if "thread_counter" not in st.session_state:
        st.session_state.thread_counter = 0

    if "total_queries" not in st.session_state:
        st.session_state.total_queries = 0

    if "total_escalations" not in st.session_state:
        st.session_state.total_escalations = 0


def initialize_system(pdf_path: str = None):
    """
    Boots up all system components: processor, vector store,
    retriever, LLM engine, and the LangGraph workflow.
    """
    with st.spinner("Initializing system components..."):
        # Step 1: Document Processor
        processor = DocumentProcessor()
        st.session_state.processor = processor

        # Step 2: Process PDF or load existing store
        if pdf_path:
            vector_store = processor.process_pdf(pdf_path)
        else:
            vector_store = processor.load_existing_store()

        st.session_state.vector_store = vector_store

        # Step 3: Set up retriever and LLM
        retriever = DocumentRetriever(vector_store)
        llm_engine = LLMEngine()

        # Step 4: Build the LangGraph workflow
        graph = build_support_graph(retriever, llm_engine)
        st.session_state.graph = graph
        st.session_state.system_ready = True

        return True


# ====================================================
# Chat Processing
# ====================================================

def process_query(query: str) -> dict:
    """
    Runs a user query through the complete LangGraph workflow.
    Returns the final state containing the response and metadata.
    """
    graph = st.session_state.graph

    # Each query gets a unique thread ID for the checkpointer
    st.session_state.thread_counter += 1
    thread_id = f"thread_{st.session_state.thread_counter}"

    # Prepare the initial state
    initial_state = {
        "query": query,
        "intent": "",
        "context": "",
        "response": "",
        "confidence": 0.0,
        "needs_escalation": False,
        "escalation_reason": "",
        "retrieval_stats": {},
        "node_trace": [],
    }

    # Invoke the graph — this runs through all nodes
    config_dict = {"configurable": {"thread_id": thread_id}}
    final_state = graph.invoke(initial_state, config=config_dict)

    # Track stats
    st.session_state.total_queries += 1
    if final_state.get("needs_escalation", False):
        st.session_state.total_escalations += 1
        st.session_state.escalation_queue.append({
            "id": thread_id,
            "query": query,
            "reason": final_state.get("escalation_reason", ""),
            "ai_response": final_state.get("response", ""),
            "timestamp": str(st.session_state.thread_counter),
        })

    st.session_state.last_state = final_state
    return final_state


# ====================================================
# UI Helper Functions
# ====================================================

def render_confidence_indicator(confidence: float):
    """Renders a colored confidence score in the sidebar."""
    if confidence >= 0.7:
        css_class = "confidence-high"
        label = "High"
    elif confidence >= 0.5:
        css_class = "confidence-mid"
        label = "Medium"
    else:
        css_class = "confidence-low"
        label = "Low"

    st.markdown(f"""
    <div class="status-card">
        <div class="status-label">Confidence</div>
        <div class="status-value {css_class}">
            {confidence:.0%} ({label})
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_intent_badge(intent: str):
    """Shows the detected intent category."""
    intent_icons = {
        "product_inquiry": "📦",
        "technical_support": "🔧",
        "billing": "💳",
        "complaint": "😤",
        "general": "💬",
        "escalation": "🚨",
    }
    icon = intent_icons.get(intent, "❓")

    st.markdown(f"""
    <div class="status-card">
        <div class="status-label">Detected Intent</div>
        <div class="status-value">{icon} {intent.replace('_', ' ').title()}</div>
    </div>
    """, unsafe_allow_html=True)


def render_retrieval_stats(stats: dict):
    """Shows document retrieval statistics."""
    if stats and stats.get("num_chunks", 0) > 0:
        st.markdown(f"""
        <div class="status-card">
            <div class="status-label">Retrieved Documents</div>
            <div class="status-value">{stats['num_chunks']} chunks
            (avg relevance: {stats['avg_relevance']:.0%})</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-card">
            <div class="status-label">Retrieved Documents</div>
            <div class="status-value confidence-low">None found</div>
        </div>
        """, unsafe_allow_html=True)


def render_node_trace(trace: list):
    """Visualizes which graph nodes were executed."""
    if trace:
        path = " → ".join(trace)
        st.markdown(f"""
        <div class="status-card">
            <div class="status-label">Workflow Path</div>
            <div class="status-value" style="font-size: 0.85rem;">{path}</div>
        </div>
        """, unsafe_allow_html=True)


# ====================================================
# Main Application Layout
# ====================================================

def main():
    init_session_state()

    # ---- Header ----
    st.markdown('<div class="main-header">🤖 NovaTech Support Assistant</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Powered by RAG + LangGraph | '
                'Intelligent Customer Support with Human Escalation</div>',
                unsafe_allow_html=True)

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown("## ⚙️ System Controls")

        # API Key status
        api_key = config.GOOGLE_API_KEY
        if api_key and api_key != "your_google_api_key_here":
            st.success("✅ API Key configured")
        else:
            st.error("❌ API Key missing")
            api_key_input = st.text_input(
                "Enter Google API Key:",
                type="password",
                help="Get your free key from https://aistudio.google.com/apikey"
            )
            if api_key_input:
                config.GOOGLE_API_KEY = api_key_input
                os.environ["GOOGLE_API_KEY"] = api_key_input

        st.markdown("---")

        # PDF Upload Section
        st.markdown("## 📄 Knowledge Base")

        # Option 1: Use default KB
        default_kb_path = "knowledge_base/customer_support_kb.pdf"
        if os.path.exists(default_kb_path):
            st.info("📋 Default knowledge base available")
            if st.button("Load Default KB", key="load_default",
                         use_container_width=True):
                initialize_system(default_kb_path)
                st.success("Default knowledge base loaded!")
                st.rerun()
        else:
            st.warning("⚠️ Generate default KB first by running:\n"
                       "`python create_sample_kb.py`")

        # Option 2: Upload custom PDF
        uploaded_file = st.file_uploader(
            "Upload Custom PDF",
            type=["pdf"],
            help="Upload your own knowledge base PDF"
        )

        if uploaded_file is not None:
            if st.button("Process Uploaded PDF", key="process_upload",
                         use_container_width=True):
                # Save uploaded file temporarily
                temp_dir = tempfile.mkdtemp()
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Clear existing vector store directory for fresh processing
                if os.path.exists(config.CHROMA_PERSIST_DIR):
                    shutil.rmtree(config.CHROMA_PERSIST_DIR)

                initialize_system(temp_path)
                st.success(f"Processed: {uploaded_file.name}")
                st.rerun()

        st.markdown("---")

        # System Status
        st.markdown("## 📊 Session Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Queries", st.session_state.total_queries)
        with col2:
            st.metric("Escalations", st.session_state.total_escalations)

        if st.session_state.system_ready:
            st.success("🟢 System Online")
        else:
            st.warning("🔴 System Offline — Load a knowledge base")

        st.markdown("---")

        # Last Query Diagnostics
        if st.session_state.last_state:
            st.markdown("## 🔍 Last Query Details")
            state = st.session_state.last_state
            render_intent_badge(state.get("intent", "unknown"))
            render_confidence_indicator(state.get("confidence", 0.0))
            render_retrieval_stats(state.get("retrieval_stats", {}))
            render_node_trace(state.get("node_trace", []))

        st.markdown("---")

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_state = None
            st.session_state.total_queries = 0
            st.session_state.total_escalations = 0
            st.session_state.escalation_queue = []
            st.rerun()

    # ---- Main Chat Area ----
    # Two-column layout: chat on left, escalation panel on right
    if st.session_state.escalation_queue:
        chat_col, escalation_col = st.columns([3, 1])
    else:
        chat_col = st.container()
        escalation_col = None

    with chat_col:
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"],
                                 avatar="🙋" if message["role"] == "user" else "🤖"):
                st.markdown(message["content"])

                # Show escalation banner if applicable
                if (message["role"] == "assistant" and
                        message.get("escalated", False)):
                    st.markdown(
                        '<div class="escalation-banner">'
                        '🚨 This query has been escalated to a human agent'
                        '</div>',
                        unsafe_allow_html=True
                    )

        # Chat input
        if prompt := st.chat_input(
            "Ask a question about NovaTech products and services...",
            disabled=not st.session_state.system_ready
        ):
            # Display user message
            st.session_state.messages.append({
                "role": "user",
                "content": prompt,
            })
            with st.chat_message("user", avatar="🙋"):
                st.markdown(prompt)

            # Process through the graph
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Thinking..."):
                    result = process_query(prompt)

                response = result.get("response", "I encountered an error.")
                st.markdown(response)

                is_escalated = result.get("needs_escalation", False)
                if is_escalated:
                    st.markdown(
                        '<div class="escalation-banner">'
                        '🚨 This query has been escalated to a human agent'
                        '</div>',
                        unsafe_allow_html=True
                    )

            # Save to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "escalated": is_escalated,
            })

            st.rerun()

    # ---- Escalation Panel ----
    if escalation_col and st.session_state.escalation_queue:
        with escalation_col:
            st.markdown("### 🚨 Escalation Queue")
            st.caption(
                f"{len(st.session_state.escalation_queue)} pending"
            )

            for i, ticket in enumerate(
                    reversed(st.session_state.escalation_queue)):
                with st.expander(
                    f"Ticket #{ticket['id']}", expanded=(i == 0)
                ):
                    st.markdown(f"**Query:** {ticket['query']}")
                    st.markdown(f"**Reason:** {ticket['reason']}")

                    # Human agent can type a response here
                    human_response = st.text_area(
                        "Human Response:",
                        key=f"human_resp_{ticket['id']}",
                        placeholder="Type the human agent's response..."
                    )

                    if st.button("Send Response",
                                 key=f"send_{ticket['id']}"):
                        if human_response:
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": (
                                    f"**[Human Agent Response]**\n\n"
                                    f"{human_response}"
                                ),
                                "escalated": False,
                            })
                            # Remove from queue
                            st.session_state.escalation_queue = [
                                t for t in st.session_state.escalation_queue
                                if t["id"] != ticket["id"]
                            ]
                            st.rerun()

    # ---- Welcome message when no chat history ----
    if not st.session_state.messages:
        if st.session_state.system_ready:
            st.markdown("""
            <div style="text-align: center; padding: 40px 20px; 
                        color: #8892b0;">
                <h3 style="color: #ccd6f6;">Welcome to NovaTech Support! 👋</h3>
                <p>I can help you with product information, billing questions,
                   technical troubleshooting, and more.</p>
                <p style="font-size: 0.9rem;">Try asking:</p>
                <p style="color: #64ffda; font-style: italic;">
                    "What is your return policy?"<br>
                    "How do I reset my password?"<br>
                    "Tell me about NovaDrive features"
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 40px 20px; 
                        color: #8892b0;">
                <h3 style="color: #ccd6f6;">Getting Started</h3>
                <p>Load a knowledge base using the sidebar to begin.</p>
                <p style="font-size: 0.9rem;">
                    1️⃣ Click <b>Load Default KB</b> in the sidebar, or<br>
                    2️⃣ Upload your own PDF document
                </p>
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
