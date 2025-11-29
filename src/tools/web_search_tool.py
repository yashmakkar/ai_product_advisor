from src.utils import config_setting
from tavily import TavilyClient
from langchain.tools import tool
from src.models.states import ProductAdvisorState
from langchain.messages import ToolMessage

tavily_client = TavilyClient(api_key=config_setting.tavily_api_key)

@tool
def web_search_tool(query: str):
    """Search for information."""
    return tavily_client.search(query)


# Tool Node
def search_node(state: ProductAdvisorState):
    """Performs the tool call"""
    result = []
    for tool in state.messages[-1].tool_calls:
        observation = web_search_tool.invoke(tool["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool["id"]))
    return {"messages": result}
