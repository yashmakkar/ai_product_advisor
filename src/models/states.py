from pydantic import BaseModel, Field
from typing_extensions import Annotated
from langchain.messages import AnyMessage
import operator
from typing import Optional

class GraphInputState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add] = Field(..., description="All messages exchanged in the conversation.")
    product_type: Optional[str] = Field(None, description="Product type the user wants advice about.")
    user_context: Optional[str] = Field(None, description="User's purpose, requirements, and budget.")
    