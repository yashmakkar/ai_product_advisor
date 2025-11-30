from src.models import ProductAdvisorState, llm
from langchain.messages import HumanMessage
from langchain.agents import create_agent
from src.tools import web_search_tool, calculator_tool
import json

def technical_research_agent(state: ProductAdvisorState) -> ProductAdvisorState:
    """Research technical specifications and requirements"""

    agent = create_agent(
        llm,
        tools=[web_search_tool, calculator_tool],
        system_prompt="""You are a technical research specialist. For the given product:
        1. Research industry standards
        2. Calculate required specifications
        3. Determine optimal technical parameters for the requirements.
        
        Return structured JSON format. Don't have markup support."""
    )

    reqs = json.dumps(state.requirements)

    response = agent.invoke({
        "messages": [HumanMessage(f"Requirements are: {reqs}")]
    })

    state.messages = response["messages"]
    state.technical_specs = json.loads(response["messages"][-1].content)
    return state

if __name__ == "__main__":
    initial_state = ProductAdvisorState(
        messages=[
            HumanMessage("I want to buy an air purifier")
        ],
        requirements= {
            'product_type': 'air purifier',
            'room_dimensions': {
                'length': 12,
                'width': 9,
                'height': 18
            },
            'location': 'Greater Noida',
            'budget_constraints': None,
            'specific_preferences': None
        }
    )
    state = technical_research_agent(initial_state)
    print(state)
    print("\n\n")
    for msg in state.messages:
        msg.pretty_print()