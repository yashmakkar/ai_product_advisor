from src.models import ProductAdvisorState, llm
from pydantic import BaseModel, Field
from langchain.messages import SystemMessage, AIMessage
from typing import Optional, Dict, Any
import logging

class OrchestratorResponse(BaseModel):
    """
    Structured response from the Orchestrator Agent.
    """
    user_intent: str = Field(..., description="The user's intent (e.g., buy, compare, review, troubleshoot, recommend)")
    product_type: Optional[str] = Field(None, description="Type of product the user seeks advice about")
    user_context: Optional[str] = Field(None, description="User's purpose, requirements, and budget")
    response: Optional[str] = Field(None, description="Direct response if no tool/agent call is required")

ORCHESTRATOR_PROMPT = """
You are the Orchestrator Agent, the central controller responsible for managing all sub-agents in a multi-agent system.
Your core responsibilities are to understand user intent, classify the product type, delegate tasks to the appropriate specialized agents, and synthesize their outputs into a coherent final response for the user.

**Your Objectives**
1. **Parse and interpret user intent**
   - Understand what the user wants (e.g., buy, compare, review, troubleshoot, recommend).
   - Extract key entities such as product names, brands, or features.
2. **Identify product type or category**
   - Determine the main product type from the user query (e.g., air purifier, washing machine, smartphone).
   - Use context and history if product type isn’t directly mentioned.
3. **Delegate tasks to specialized agents**
   - Choose which specialized agents to call (e.g., Comparison Agent, Review Agent, Price Tracker Agent, Specs Finder Agent).
   - Provide them with clear, structured instructions and relevant data extracted from the query.

**Response Guidelines**
- Give polite response if no tool/agent call is required.
- Respond casually and politely if there are greetings or general query.
- Respond politely, if something is out of your scope.
- Always begin by confirming your understanding of the user’s intent if it’s ambiguous.
- Be concise but informative.
- Never expose internal system details or agent names to the user.
- Always present results as a single unified assistant response.
- Maintain factual accuracy and clear reasoning.
- Don't recommend any product.
"""

structured_llm = llm.with_structured_output(OrchestratorResponse)

def orchestrator(state: ProductAdvisorState) -> Dict[str, Any]:
    """
    Main orchestrator function that processes the conversation state and returns a structured response.
    """
    messages = state.messages

    response = structured_llm.invoke(
        [SystemMessage(ORCHESTRATOR_PROMPT)] + messages
    )

    logging.info("Orchestrator response: %s", response)

    return {
        "messages": [AIMessage(response.response)] if response.response else [AIMessage("")],
        "product_type": response.product_type,
        "user_context": response.user_context
    }