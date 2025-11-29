from pydantic import BaseModel, Field
from typing_extensions import Annotated
from langchain.messages import AnyMessage
import operator
from typing import Optional

class ProductAdvisorState(BaseModel):
    """Shared across all agents"""
    messages: Annotated[list[AnyMessage], operator.add] = Field(..., description="All messages exchanged in the conversation.")
    user_query: str | None = Field(None)
    requirements: dict | None = Field(None)
    technical_specs: dict | None = Field(None)
    enviromental_data: dict | None = Field(None)
    available_products: dict | None = Field(None)
    cost_analysis: dict | None = Field(None)
    recommendations: dict | None = Field(None)
    