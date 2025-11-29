from src.models import ProductAdvisorState, llm
from langchain.messages import SystemMessage, HumanMessage
import json

def requirements_analyzer_agent(state: ProductAdvisorState) -> ProductAdvisorState:
    """Analyze and structure user requirements"""

    system = SystemMessage(
        """
        You are a requirements analyst. Extract structured information from user queries. Requirements can be:
            - Product type
            - Room dimensions
            - Location
            - Budget constraints
            - Specific preferences
            
            If information is missing, formulate clarifying questions.
            Return structured JSON format. Don't have markup support.
        """
    )

    msg = state.messages[-1]

    response = llm.invoke([system, msg])

    state.messages = [response]

    return state

if __name__ == "__main__":
    initial_state = ProductAdvisorState(
        messages=[
            HumanMessage("I want to buy an air purifier")
        ]
    )
    state = requirements_analyzer_agent(initial_state)
    print(state)
    for msg in state.messages:
        msg.pretty_print()