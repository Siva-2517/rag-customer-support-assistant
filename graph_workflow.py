"""
LangGraph Workflow Module
===========================
Defines the complete graph-based workflow for the customer support system.

This is the central orchestration layer that ties together all components:
  - Intent classification
  - Document retrieval
  - Response generation
  - Confidence evaluation
  - Human-in-the-loop escalation

Graph Architecture:
  ┌─────────────────┐
  │  classify_intent │  ← Entry point: determines query category
  └────────┬────────┘
           │
     ┌─────┴──────────────────────┐
     │ (conditional routing)       │
     ▼                             ▼
  ┌────────────┐          ┌───────────────┐
  │ retrieve   │          │ handle_general│  ← off-topic queries
  │ _context   │          └───────┬───────┘
  └─────┬──────┘                  │
        │                         │
        ▼                         │
  ┌─────────────┐                 │
  │ generate    │                 │
  │ _response   │                 │
  └─────┬───────┘                 │
        │                         │
        ▼                         │
  ┌──────────────┐                │
  │  evaluate    │                │
  │ _confidence  │                │
  └─────┬────────┘                │
        │                         │
   ┌────┴────────┐                │
   │ (conditional)                │
   ▼             ▼                │
┌────────┐  ┌──────────┐          │
│escalate│  │ format   │◄─────────┘
│_human  │  │ _output  │
└───┬────┘  └────┬─────┘
    │            │
    └──────┬─────┘
           ▼
         [END]

The graph uses LangGraph's StateGraph to maintain state across nodes
and conditional edges to implement dynamic routing logic.
"""

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from retriever import DocumentRetriever
from llm_engine import LLMEngine
import config


# ====================================================
# State Schema
# ====================================================
# This TypedDict defines the complete state that flows
# between graph nodes. Each node reads from and writes
# to this shared state object.

class SupportState(TypedDict):
    """State object carrying all data through the workflow."""
    query: str                    # User's original question
    intent: str                   # Classified intent category
    context: str                  # Retrieved document text
    response: str                 # Generated answer
    confidence: float             # Response confidence score (0-1)
    needs_escalation: bool        # Flag for human escalation
    escalation_reason: str        # Explanation for why escalation triggered
    retrieval_stats: dict         # Stats about retrieved documents
    node_trace: list              # Track which nodes were visited


# ====================================================
# Node Functions
# ====================================================
# Each function represents a processing step in the workflow.
# They receive the current state and return a dictionary
# of state updates (only the fields that changed).


def classify_intent_node(state: SupportState) -> dict:
    """
    Node 1: Intent Classification
    Analyzes the user's query to determine its category.
    This drives the conditional routing that follows.
    """
    query = state["query"]
    llm_engine = classify_intent_node.llm_engine

    intent = llm_engine.classify_intent(query)
    print(f"  -> Intent classified as: {intent}")

    return {
        "intent": intent,
        "node_trace": state.get("node_trace", []) + ["classify_intent"],
    }


def retrieve_context_node(state: SupportState) -> dict:
    """
    Node 2: Context Retrieval
    Searches ChromaDB for document chunks relevant to the query.
    This only runs for knowledge-based queries (product, technical, billing).
    """
    query = state["query"]
    retriever = retrieve_context_node.retriever

    results = retriever.retrieve_relevant_chunks(query)
    context = retriever.format_context(results)
    stats = retriever.get_retrieval_summary(results)

    return {
        "context": context,
        "retrieval_stats": stats,
        "node_trace": state.get("node_trace", []) + ["retrieve_context"],
    }


def generate_response_node(state: SupportState) -> dict:
    """
    Node 3: Response Generation
    Uses the LLM to create an answer grounded in retrieved context.
    The prompt specifically instructs the model to only use provided context.
    """
    query = state["query"]
    context = state["context"]
    llm_engine = generate_response_node.llm_engine

    response = llm_engine.generate_response(query, context)

    return {
        "response": response,
        "node_trace": state.get("node_trace", []) + ["generate_response"],
    }


def handle_general_node(state: SupportState) -> dict:
    """
    Node 4: General Response Handler
    Handles greetings and off-topic queries without document retrieval.
    Responds conversationally and gently redirects to support topics.
    """
    query = state["query"]
    llm_engine = handle_general_node.llm_engine

    response = llm_engine.generate_general_response(query)

    return {
        "response": response,
        "context": "",
        "confidence": 0.9,  # High confidence for general responses
        "needs_escalation": False,
        "retrieval_stats": {"num_chunks": 0, "avg_relevance": 0.0,
                            "max_relevance": 0.0, "sources": []},
        "node_trace": state.get("node_trace", []) + ["handle_general"],
    }


def evaluate_confidence_node(state: SupportState) -> dict:
    """
    Node 5: Confidence Evaluation
    Scores the quality and reliability of the generated response.
    Low scores trigger escalation to a human agent.
    """
    query = state["query"]
    context = state["context"]
    response = state["response"]
    llm_engine = evaluate_confidence_node.llm_engine

    confidence = llm_engine.evaluate_confidence(query, context, response)
    print(f"  -> Confidence score: {confidence:.2f}")

    # Determine if escalation is needed based on confidence
    needs_escalation = confidence < config.CONFIDENCE_THRESHOLD

    # Check if no relevant documents were found
    stats = state.get("retrieval_stats", {})
    if stats.get("num_chunks", 0) == 0:
        needs_escalation = True

    escalation_reason = ""
    if needs_escalation:
        if confidence < config.CONFIDENCE_THRESHOLD:
            escalation_reason = (
                f"Low confidence score ({confidence:.2f}). The system is not "
                f"confident enough in this answer to present it without review."
            )
        if stats.get("num_chunks", 0) == 0:
            escalation_reason = (
                "No relevant documents found in the knowledge base. "
                "This query may require information not in our current database."
            )

    return {
        "confidence": confidence,
        "needs_escalation": needs_escalation,
        "escalation_reason": escalation_reason,
        "node_trace": state.get("node_trace", []) + ["evaluate_confidence"],
    }


def escalate_to_human_node(state: SupportState) -> dict:
    """
    Node 6: Human Escalation (HITL)
    Marks the conversation for human agent intervention.
    This node prepares the escalation with all relevant context
    so the human agent has full visibility into what was attempted.
    """
    intent = state.get("intent", "unknown")
    reason = state.get("escalation_reason", "")

    # If we arrived here directly from intent routing (complaint/escalation),
    # set an appropriate reason
    if not reason:
        if intent == "complaint":
            reason = (
                "Customer complaint detected. These require empathetic "
                "human handling to ensure customer satisfaction."
            )
        elif intent == "escalation":
            reason = (
                "Customer explicitly requested to speak with a human agent."
            )
        else:
            reason = "Query requires human expertise to resolve properly."

    # Build a handoff message that appears in the chat
    escalation_message = (
        "I understand your concern. I am connecting you with a human support "
        "agent who can better assist you. A team member will review your query "
        "shortly.\n\n"
        f"**Escalation Reason:** {reason}\n\n"
        "In the meantime, you can also reach us at:\n"
        "- Email: support@novatech.com\n"
        "- Phone: 1800-123-NOVA (Enterprise customers)"
    )

    return {
        "response": escalation_message,
        "needs_escalation": True,
        "escalation_reason": reason,
        "confidence": 0.0,
        "node_trace": state.get("node_trace", []) + ["escalate_to_human"],
    }


def format_output_node(state: SupportState) -> dict:
    """
    Node 7: Output Formatter
    Final node that ensures the response is clean and complete.
    Also appends source attribution when available.
    """
    response = state.get("response", "")
    stats = state.get("retrieval_stats", {})

    # Add source info if we retrieved documents
    if stats.get("num_chunks", 0) > 0:
        sources = ", ".join(stats.get("sources", []))
        response += f"\n\n*Sources: {sources}*"

    return {
        "response": response,
        "node_trace": state.get("node_trace", []) + ["format_output"],
    }


# ====================================================
# Routing Functions
# ====================================================
# These functions implement conditional edges in the graph.
# They examine the current state and return the name of
# the next node to execute.


def route_after_intent(state: SupportState) -> str:
    """
    Decides the next node based on classified intent.

    Routing logic:
      - complaint/escalation -> escalate_to_human (skip RAG entirely)
      - general -> handle_general (no document retrieval needed)
      - everything else -> retrieve_context (full RAG pipeline)
    """
    intent = state["intent"]

    if intent in config.ESCALATION_INTENTS:
        print(f"  -> Routing to ESCALATION (intent: {intent})")
        return "escalate_to_human"
    elif intent == "general":
        print(f"  -> Routing to GENERAL response")
        return "handle_general"
    else:
        print(f"  -> Routing to RAG RETRIEVAL (intent: {intent})")
        return "retrieve_context"


def route_after_confidence(state: SupportState) -> str:
    """
    Decides whether to finalize the response or escalate.

    Routing logic:
      - needs_escalation is True -> escalate_to_human
      - otherwise -> format_output (serve the response)
    """
    if state.get("needs_escalation", False):
        print(f"  -> Routing to ESCALATION (confidence too low)")
        return "escalate_to_human"
    else:
        print(f"  -> Routing to OUTPUT (confidence acceptable)")
        return "format_output"


# ====================================================
# Graph Builder
# ====================================================

def build_support_graph(retriever: DocumentRetriever,
                        llm_engine: LLMEngine):
    """
    Constructs and compiles the complete LangGraph workflow.

    This function:
      1. Injects dependencies (retriever, LLM) into node functions
      2. Creates the state graph with all nodes
      3. Defines edges (fixed and conditional)
      4. Adds a checkpointer for HITL support
      5. Compiles and returns the runnable graph

    Args:
        retriever: Initialized DocumentRetriever instance.
        llm_engine: Initialized LLMEngine instance.

    Returns:
        Compiled LangGraph application ready to invoke.
    """
    # ---- Inject dependencies into node functions ----
    # We attach external dependencies as function attributes
    # so nodes can access them without global state
    classify_intent_node.llm_engine = llm_engine
    retrieve_context_node.retriever = retriever
    generate_response_node.llm_engine = llm_engine
    handle_general_node.llm_engine = llm_engine
    evaluate_confidence_node.llm_engine = llm_engine

    # ---- Build the graph ----
    workflow = StateGraph(SupportState)

    # Register all processing nodes
    workflow.add_node("classify_intent", classify_intent_node)
    workflow.add_node("retrieve_context", retrieve_context_node)
    workflow.add_node("generate_response", generate_response_node)
    workflow.add_node("handle_general", handle_general_node)
    workflow.add_node("evaluate_confidence", evaluate_confidence_node)
    workflow.add_node("escalate_to_human", escalate_to_human_node)
    workflow.add_node("format_output", format_output_node)

    # ---- Define edges (the flow between nodes) ----

    # Entry point: every query starts with intent classification
    workflow.add_edge(START, "classify_intent")

    # After intent classification, route conditionally
    workflow.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "retrieve_context": "retrieve_context",
            "handle_general": "handle_general",
            "escalate_to_human": "escalate_to_human",
        },
    )

    # After retrieval, always generate a response
    workflow.add_edge("retrieve_context", "generate_response")

    # After generation, evaluate confidence
    workflow.add_edge("generate_response", "evaluate_confidence")

    # After confidence check, route conditionally
    workflow.add_conditional_edges(
        "evaluate_confidence",
        route_after_confidence,
        {
            "escalate_to_human": "escalate_to_human",
            "format_output": "format_output",
        },
    )

    # General responses go straight to output
    workflow.add_edge("handle_general", "format_output")

    # Terminal nodes
    workflow.add_edge("escalate_to_human", END)
    workflow.add_edge("format_output", END)

    # ---- Compile with checkpointer for HITL ----
    # MemorySaver stores graph state in memory, enabling
    # the HITL feature to pause and resume conversations
    checkpointer = MemorySaver()
    compiled_graph = workflow.compile(checkpointer=checkpointer)

    print("Support workflow graph compiled successfully")
    return compiled_graph
