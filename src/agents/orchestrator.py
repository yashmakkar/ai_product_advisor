import logging
from typing import Literal

from langchain.messages import AIMessage, SystemMessage
from pydantic import BaseModel, Field

from src.models import ProductAdvisorState, llm

MAX_QUESTION_ROUNDS = 2


class Analysis(BaseModel):
    intent: Literal["product_request", "other"]
    product_type: str | None = Field(None, description="e.g. air purifier, laptop, washing machine")
    location: str | None = Field(None, description="City, if the user gave one")
    budget_inr: int | None = Field(None, description="Maximum budget in rupees")
    preferences: list[str] = Field(default_factory=list, description="Room size, intended use, household size, brands, must-haves")
    assumptions: list[str] = Field(default_factory=list, description="Anything you assumed because the user did not say")
    ready: bool = Field(..., description="True when there is enough to research products")
    reply: str | None = Field(None, description="Question or short answer to show the user when not ready")


ANALYZE_PROMPT = """
You are a product advisor for shoppers in India. Read the whole conversation.

- intent is "product_request" if the user wants help choosing or comparing a product, including follow-ups to earlier recommendations. Otherwise "other".
- For "other" (greetings, unrelated questions), set reply to a short polite answer and ready to false.
- To be ready you need the budget and whatever sizes the product: room size for appliances that serve a room, main use for a laptop, household size for a washing machine. Ask for a location only if climate or air quality affects the choice.
- If something required is missing, set ready to false and ask for all of it in one short message in reply.
- If the user does not know or does not care, assume a sensible value, record it in assumptions and set ready to true.
- Never recommend a product yourself and never mention agents or internal steps.
"""

NO_MORE_QUESTIONS = "\nYou may not ask any more questions. Assume sensible values, list them in assumptions and set ready to true."

structured_llm = llm.with_structured_output(Analysis)


def analyze(state: ProductAdvisorState) -> dict:
    """Understand the request: either reply to the user or hand requirements to research."""
    rounds = 0
    for message in state.messages:
        if message.name == "clarify":
            rounds += 1
        elif message.name == "recommend":
            rounds = 0
    out_of_questions = rounds >= MAX_QUESTION_ROUNDS

    prompt = ANALYZE_PROMPT + (NO_MORE_QUESTIONS if out_of_questions else "")
    result = structured_llm.invoke([SystemMessage(prompt)] + state.messages)
    logging.info("Analysis: %s", result)

    is_request = result.intent == "product_request"
    if is_request and result.product_type and (result.ready or out_of_questions):
        return {"requirements": result.model_dump(exclude={"intent", "ready", "reply"})}

    reply = result.reply or "Which product are you looking for, and what is your budget?"
    return {
        "requirements": None,
        "messages": [AIMessage(reply, name="clarify" if is_request else None)],
    }
