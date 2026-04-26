"""
LLM Engine Module
==================
Manages all interactions with the Google Gemini language model.

This module provides specialized prompt templates for different
tasks in our support workflow:
  - Intent classification (categorizing user queries)
  - Customer support response generation (answering with context)
  - Confidence evaluation (scoring answer reliability)

Each prompt is carefully designed to produce structured, predictable
outputs that the graph workflow can parse and route on.

We use Gemini 2.0 Flash because:
  - Free tier availability for development and small deployments
  - Fast response times suitable for customer support use cases
  - Good instruction-following for structured output formats
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
import config


class LLMEngine:
    """
    Wraps Google Gemini LLM with task-specific prompt templates
    for the customer support workflow.
    """

    def __init__(self):
        # Initialize the Gemini model through LangChain's interface
        self.llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=config.LLM_TEMPERATURE,
            max_output_tokens=config.LLM_MAX_TOKENS,
        )

        # Build our specialized prompt chains
        self._setup_prompts()

    def _setup_prompts(self):
        """
        Creates prompt templates for each stage of the workflow.
        Each template is designed to produce consistent, parseable output.
        """

        # ------ Intent Classification Prompt ------
        # This prompt asks the LLM to analyze the query and return
        # a single intent category. We restrict output to our known
        # categories to make routing deterministic.
        self.intent_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an intent classifier for {company_name} customer support. "
             "Analyze the user's message and classify it into exactly ONE intent category.\n\n"
             "Available categories:\n"
             "- product_inquiry: Questions about product features, capabilities, comparisons\n"
             "- technical_support: Troubleshooting, how-to questions, error reports, setup help\n"
             "- billing: Payment issues, pricing questions, subscription changes, refund requests\n"
             "- complaint: Expressing frustration, dissatisfaction, demanding manager/supervisor\n"
             "- general: Greetings, off-topic questions, casual conversation\n"
             "- escalation: Explicitly asking to speak with a human agent or manager\n\n"
             "Respond with ONLY the category name, nothing else."),
            ("human", "{query}"),
        ])
        self.intent_chain = self.intent_prompt | self.llm

        # ------ Response Generation Prompt ------
        # This prompt instructs the LLM to answer using ONLY the provided
        # context. This is the core RAG behavior — grounding responses
        # in retrieved documents rather than the model's training data.
        self.response_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful customer support agent for {company_name}. "
             "Answer the customer's question using ONLY the information from the "
             "provided context below. Be friendly, professional, and concise.\n\n"
             "Rules you must follow:\n"
             "1. Only use information present in the context to answer\n"
             "2. If the context does not contain enough information, say so honestly\n"
             "3. Do not make up information or guess answers\n"
             "4. Format your response clearly with steps if applicable\n"
             "5. Keep your tone warm and professional\n\n"
             "Context from knowledge base:\n{context}"),
            ("human", "{query}"),
        ])
        self.response_chain = self.response_prompt | self.llm

        # ------ Confidence Evaluation Prompt ------
        # After generating a response, we ask the model to evaluate
        # how confident it is. This score drives escalation decisions.
        self.confidence_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are evaluating the quality of a customer support response. "
             "Given the original question, the context that was available, and "
             "the generated response, rate the confidence level.\n\n"
             "Consider these factors:\n"
             "- Does the context directly address the question?\n"
             "- Is the response fully supported by the context?\n"
             "- Are there any gaps or uncertainties in the answer?\n\n"
             "Respond with ONLY a number between 0.0 and 1.0:\n"
             "  0.0 to 0.3 = Context is irrelevant, answer is unreliable\n"
             "  0.3 to 0.5 = Partial match, answer may be incomplete\n"
             "  0.5 to 0.7 = Reasonable match, answer is mostly correct\n"
             "  0.7 to 1.0 = Strong match, answer is well-supported\n\n"
             "Respond with ONLY the decimal number, nothing else."),
            ("human",
             "Question: {query}\n\n"
             "Available Context: {context}\n\n"
             "Generated Response: {response}"),
        ])
        self.confidence_chain = self.confidence_prompt | self.llm

        # ------ General Response Prompt ------
        # For general/off-topic queries where no context retrieval is needed
        self.general_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a friendly customer support agent for {company_name}. "
             "The user's message appears to be a general greeting or off-topic question. "
             "Respond politely, and if appropriate, guide them toward how you can help "
             "with product-related questions.\n"
             "Keep responses brief and conversational."),
            ("human", "{query}"),
        ])
        self.general_chain = self.general_prompt | self.llm

    def classify_intent(self, query: str) -> str:
        """
        Determines which support category the user's query belongs to.
        Returns one of the predefined intent categories.

        Args:
            query: The user's raw message text.

        Returns:
            String containing the classified intent category.
        """
        result = self.intent_chain.invoke({
            "company_name": config.COMPANY_NAME,
            "query": query,
        })
        # Extract and clean the intent string
        intent = result.content.strip().lower()

        # Validate against known categories — fall back to "general"
        # if the LLM produces an unexpected value
        if intent not in config.INTENT_CATEGORIES:
            print(f"Warning: LLM returned unknown intent '{intent}', "
                  f"defaulting to 'general'")
            intent = "general"

        return intent

    def generate_response(self, query: str, context: str) -> str:
        """
        Generates a customer support response grounded in the
        provided context from the knowledge base.

        Args:
            query: The user's question.
            context: Formatted text from retrieved document chunks.

        Returns:
            The generated response string.
        """
        result = self.response_chain.invoke({
            "company_name": config.COMPANY_NAME,
            "query": query,
            "context": context if context else "No relevant context found.",
        })
        return result.content

    def generate_general_response(self, query: str) -> str:
        """
        Generates a response for general/off-topic queries
        without using any document context.

        Args:
            query: The user's general message.

        Returns:
            A friendly conversational response.
        """
        result = self.general_chain.invoke({
            "company_name": config.COMPANY_NAME,
            "query": query,
        })
        return result.content

    def evaluate_confidence(self, query: str, context: str,
                            response: str) -> float:
        """
        Scores how confident we should be in the generated response.
        This score determines whether the query needs human escalation.

        Args:
            query: Original user question.
            context: The context that was provided to generate the response.
            response: The generated response to evaluate.

        Returns:
            Float between 0.0 and 1.0 indicating confidence level.
        """
        result = self.confidence_chain.invoke({
            "query": query,
            "context": context if context else "No context available.",
            "response": response,
        })

        try:
            score = float(result.content.strip())
            # Clamp to valid range
            return max(0.0, min(1.0, score))
        except ValueError:
            # If LLM doesn't return a valid number, assume low confidence
            # to trigger human review (safer to escalate than to give
            # a potentially wrong answer)
            print(f"Warning: Could not parse confidence score "
                  f"from '{result.content}', defaulting to 0.3")
            return 0.3
