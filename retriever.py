"""
Retriever Module
==================
Handles similarity-based document retrieval from ChromaDB.

The retriever is the bridge between user queries and the knowledge base.
When a user asks a question, this module:
  1. Converts the query text into an embedding vector
  2. Searches ChromaDB for the most similar document chunks
  3. Filters results below a relevance threshold
  4. Formats the relevant chunks into context for the LLM

This separation from the document processor follows single-responsibility
principle — processing handles ingestion, retriever handles querying.
"""

from langchain_chroma import Chroma
import config


class DocumentRetriever:
    """
    Wraps ChromaDB similarity search with relevance filtering
    and context formatting capabilities.
    """

    def __init__(self, vector_store: Chroma):
        """
        Args:
            vector_store: An initialized Chroma instance containing
                         the embedded document chunks.
        """
        self.vector_store = vector_store
        self.top_k = config.RETRIEVAL_TOP_K
        self.threshold = config.SIMILARITY_THRESHOLD

    def retrieve_relevant_chunks(self, query: str) -> list:
        """
        Finds the most relevant document chunks for a given query
        using cosine similarity search.

        Args:
            query: The user's question or search text.

        Returns:
            List of (Document, score) tuples sorted by relevance.
            Only includes results above the similarity threshold.
        """
        # similarity_search_with_relevance_scores returns (doc, score) pairs
        # where score is between 0 (dissimilar) and 1 (identical)
        results = self.vector_store.similarity_search_with_relevance_scores(
            query=query,
            k=self.top_k,
        )

        # Filter out chunks that are too dissimilar to be useful
        # This prevents the LLM from receiving irrelevant context
        filtered = [
            (doc, score) for doc, score in results
            if score >= self.threshold
        ]

        if filtered:
            scores_summary = ", ".join(f"{s:.3f}" for _, s in filtered)
            print(f"Retrieved {len(filtered)} relevant chunks "
                  f"(scores: {scores_summary})")
        else:
            print("No relevant chunks found above threshold "
                  f"({self.threshold})")

        return filtered

    def format_context(self, results: list) -> str:
        """
        Converts retrieved document chunks into a single formatted
        string that can be injected into the LLM prompt.

        Each chunk is labeled with its source and page number
        so the LLM can attribute information in its response.

        Args:
            results: List of (Document, score) tuples from retrieval.

        Returns:
            Formatted context string ready for the LLM prompt.
            Returns empty string if no relevant chunks exist.
        """
        if not results:
            return ""

        context_parts = []
        for idx, (doc, score) in enumerate(results, start=1):
            # Extract metadata for source attribution
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "N/A")

            context_parts.append(
                f"--- Source Document {idx} (Page {page}, "
                f"Relevance: {score:.2f}) ---\n"
                f"{doc.page_content}"
            )

        return "\n\n".join(context_parts)

    def get_retrieval_summary(self, results: list) -> dict:
        """
        Generates a summary of retrieval results for display in
        the UI (number of docs found, average relevance, etc.)

        Args:
            results: List of (Document, score) tuples.

        Returns:
            Dictionary with retrieval statistics.
        """
        if not results:
            return {
                "num_chunks": 0,
                "avg_relevance": 0.0,
                "max_relevance": 0.0,
                "sources": [],
            }

        scores = [score for _, score in results]
        sources = list(set(
            f"Page {doc.metadata.get('page', 'N/A')}"
            for doc, _ in results
        ))

        return {
            "num_chunks": len(results),
            "avg_relevance": sum(scores) / len(scores),
            "max_relevance": max(scores),
            "sources": sources,
        }
