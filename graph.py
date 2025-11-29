from langgraph.graph import StateGraph, START, END
from src.models import GraphInputState
from src.agents import (
    orchestrator,
    context_agent
)
from tools.web_search_tool import search_node
from typing import Literal

def should_continue(state: GraphInputState) -> Literal["search_tool", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state.messages
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "search_tool"

    # Otherwise, we stop (reply to the user)
    return END


builder = StateGraph(GraphInputState)

builder.add_node("orchestrator", orchestrator)
builder.add_node("context_agent", context_agent)
builder.add_node("search_tool", search_node)

builder.add_edge(START, "orchestrator")
builder.add_edge("orchestrator", "context_agent")
builder.add_conditional_edges(
    "context_agent",
    should_continue,
    ["search_tool", END]
)
builder.add_edge("search_tool","context_agent")



graph = builder.compile()

