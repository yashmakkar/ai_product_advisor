from pydantic import BaseModel, Field
from typing_extensions import Annotated
from langchain.messages import AnyMessage
import operator
from typing import Optional

class GraphInputState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add] = Field(..., description="This contains all messages")
    product_type: Optional[str] = Field(None, description="Product type user want to get advise about")
    