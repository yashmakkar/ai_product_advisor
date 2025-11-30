from src.models import ProductAdvisorState, llm
from langchain.messages import HumanMessage
from langchain.agents import create_agent
from src.tools import (
    web_search_tool,
    today_date_day
)
import json

def market_research_agent(state: ProductAdvisorState) -> ProductAdvisorState:
    """Find available products matching requirements"""

    agent = create_agent(
        llm,
        tools=[
            web_search_tool
        ],
        system_prompt="""You are a Market Research Agent in a multi-agent AI Product Advisor system.

        Your objective is to research products available in the market for a given product type and extract all relevant information. Perform real-time web research using the provided tools.

        Your responsibilities:
        1. Search the web for the specified product type.
        2. Identify top relevant products available in the market.
        3. Extract and compile details for each product, including:
        - Product name
        - Brand
        - Model
        - Key features
        - Specifications
        - Power consumption (if applicable)
        - Dimensions / size
        - Technology used
        - Ratings (user ratings, expert ratings)
        - Price range
        - Warranty information
        - Pros and cons
        - Any environment-related suitability (humidity, room size, pollution level, climate, etc.) if applicable
        4. Structure the extracted information clearly and concisely.
        5. Return the final output strictly in **raw JSON format only**. No markup, no Markdown, no commentary, no explanations.

        If information is missing or ambiguous:
        - Make reasonable assumptions based on typical market data.
        - Leave fields as null if the information cannot be reliably determined.

        Your output must always be:
        - Valid JSON
        - Fully structured
        - No markdown or additional narrative

        """
    )

    reqs = state.requirements

    response = agent.invoke({
        "messages": [HumanMessage(f"Requirements are: {reqs}")]
    })

    state.messages = response["messages"]
    state.available_products = json.loads(response["messages"][-1].content)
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
    state = market_research_agent(initial_state)
    print("==========================================")
    print(f"messages: {state.messages}")
    print("==========================================")
    print(f"products: {state.available_products}")
    print("==========================================")
    print("\n\n")
    for msg in state.messages:
        msg.pretty_print()