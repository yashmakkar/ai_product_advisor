import json

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.agents.structured_output import ToolStrategy
from langchain.messages import HumanMessage, ToolMessage

from src.models import llm


def research(schema, tools, system_prompt: str, context: dict, max_tool_calls: int = 6) -> dict:
    """Run a tool-using agent that must finish with a `schema` instance in result["structured_response"]."""

    @wrap_model_call
    def limit_tools(request, handler):
        # Take the tools away rather than ending the run, so the model still has to answer.
        if sum(isinstance(m, ToolMessage) for m in request.messages) >= max_tool_calls:
            request = request.override(tools=[])
        return handler(request)

    agent = create_agent(
        llm,
        tools=tools,
        system_prompt=system_prompt,
        middleware=[limit_tools],
        response_format=ToolStrategy(schema),
    )
    return agent.invoke(
        {"messages": [HumanMessage(json.dumps(context, ensure_ascii=False))]},
        {"recursion_limit": 4 * max_tool_calls + 10},
    )
