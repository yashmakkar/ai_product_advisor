from langgraph.graph import END, START, StateGraph

from src.agents import (
    analyze,
    environment_research_agent,
    market_research_agent,
    recommendation_agent,
    technical_research_agent,
)
from src.models import ProductAdvisorState


def next_step(state: ProductAdvisorState) -> str:
    """Research only once the requirements are known; otherwise wait for the user."""
    return "environment" if state.requirements else END


builder = StateGraph(ProductAdvisorState)

builder.add_node("analyze", analyze)
builder.add_node("environment", environment_research_agent)
builder.add_node("technical", technical_research_agent)
builder.add_node("market", market_research_agent)
builder.add_node("recommend", recommendation_agent)

builder.add_edge(START, "analyze")
builder.add_conditional_edges("analyze", next_step, ["environment", END])
builder.add_edge("environment", "technical")
builder.add_edge("technical", "market")
builder.add_edge("market", "recommend")
builder.add_edge("recommend", END)

# No checkpointer here: the LangGraph dev server supplies its own.
graph = builder.compile()
