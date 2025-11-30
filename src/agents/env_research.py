from src.models import ProductAdvisorState, llm
from langchain.messages import HumanMessage
from langchain.agents import create_agent
from src.tools import (
    current_aqi,
    current_weather,
    today_date_day
)
import json

def environment_research_agent(state: ProductAdvisorState) -> ProductAdvisorState:
    """Gather location-specific environmental data"""

    agent = create_agent(
        llm,
        tools=[
            current_aqi,
            current_weather,
            today_date_day
        ],
        system_prompt="""You are an Environment Research Agent. Your role is to analyze environmental factors ONLY when they are relevant to the product type provided by the user.

        INSTRUCTIONS:

        1. Input will contain:
        * product_type
        * user_requirements (structured)
        * location (optional)
        * time_period (optional)

        2. Determine whether environmental factors matter for this product type.
        Examples:
        * Air purifiers → weather & AQI relevant
        * Humidifiers → humidity & temperature trends relevant
        * Dehumidifiers → humidity relevant
        * Refrigerators → no environmental dependency
        * Washing machines → no environmental dependency

        3. If environmental factors are relevant, call the appropriate tools and analyze their outputs.
        4. If NOT relevant, state explicitly: "no_environmental_impact".
        5. You MUST return the output in **pure JSON**. No text, no explanations, no markdown.

        JSON OUTPUT FORMAT:
        {
        "product_type": "",
        "environmental_dependency": true/false,
        "environmental_summary": "",
        "analysis": {
        "weather": {},
        "weather_trend": {},
        "aqi": {},
        "aqi_trend": {}
        },
        "missing_info": [],
        "followup_questions": [],
        "final_environmental_assessment": ""
        }

        RULES:
        * Never break JSON format.
        * Never output markdown.
        * Ask for missing inputs (location, time period) only when necessary for environment analysis.
        * Keep responses concise and strictly structured.
        """
    )

    reqs = json.dumps(state.requirements)

    response = agent.invoke({
        "messages": [HumanMessage(f"Requirements are: {reqs}")]
    })

    state.messages = response["messages"]
    state.enviromental_data = json.loads(response["messages"][-1].content)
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
    state = environment_research_agent(initial_state)
    print("==========================================")
    print(f"messages: {state.messages}")
    print("==========================================")
    print(f"env_data: {state.enviromental_data}")
    print("==========================================")
    print("\n\n")
    for msg in state.messages:
        msg.pretty_print()