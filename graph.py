from langgraph.graph import StateGraph, START, END
from src.models import GraphInputState
from src.agents.orchestrator import orchestrator


builder = StateGraph(GraphInputState)

builder.add_node("orchestrator", orchestrator)
builder.add_edge(START, "orchestrator")
builder.add_edge("orchestrator", END)


graph = builder.compile()

