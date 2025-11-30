from src.utils import config_setting
from tavily import TavilyClient
from langchain.tools import tool

tavily_client = TavilyClient(api_key=config_setting.tavily_api_key)

@tool
def web_search_tool(query: str):
    """Search for information."""
    return tavily_client.search(query)
