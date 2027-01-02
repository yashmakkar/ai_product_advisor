from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import Annotated


class ProductAdvisorState(BaseModel):
    """Shared across all agents"""
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list, description="The user's messages and the advisor's replies.")
    requirements: dict | None = Field(None, description="Set only when there is enough to start research.")
    environmental_data: dict | None = Field(None)
    technical_specs: dict | None = Field(None)
    available_products: list[dict] | None = Field(None)
    recommendations: list[dict] | None = Field(None)
