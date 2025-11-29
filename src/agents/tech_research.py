from src.models import ProductAdvisorState, llm
from langchain.messages import SystemMessage, HumanMessage
from langchain.agents import create_agent
from src.tools import web_search_tool, calculator_tool
import json

def technical_research_agent(state: ProductAdvisorState) -> ProductAdvisorState:
    """Research technical specifications and requirements"""

    agent = create_agent(
        llm,
        tools=[web_search_tool, calculator_tool],
        system_prompt="""You are a technical research specialist. For the given product:
        1. Calculate required specifications (e.g., CADR for air purifiers)
        2. Research industry standards
        3. Determine optimal technical parameters
        
        For air purifiers:
        - CADR (Clean Air Delivery Rate) = Room Volume × Air Changes/Hour ÷ 60
        - Recommended: 5 air changes/hour for polluted areas
        - Filter types: HEPA, activated carbon
        - Coverage area requirements"""
    )

    reqs = json.dumps(state.requirements)

    response = agent.invoke({
        "messages": [HumanMessage(f"Requirements are: {reqs}")]
    })

    state.messages = response["messages"]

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
    for msg in state.messages:
        msg.pretty_print()