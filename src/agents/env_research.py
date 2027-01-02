from pydantic import BaseModel, Field

from src.agents.research import research
from src.models import ProductAdvisorState
from src.tools import current_aqi, current_weather, today_date_day


class EnvironmentReport(BaseModel):
    relevant: bool = Field(..., description="Whether climate or air quality affects this purchase")
    summary: str = Field(..., description="One or two sentences; empty if not relevant")
    factors: list[str] = Field(default_factory=list, description="Readings that matter, e.g. 'AQI 210'")


PROMPT = """You analyse environmental factors for a product purchase.
Use tools only if climate or air quality affects the choice (air purifiers, humidifiers, air conditioners: yes; laptops, washing machines, refrigerators: no) and a location is given.
Report only readings the tools returned. If a tool fails, say the reading is unavailable."""


def environment_research_agent(state: ProductAdvisorState) -> dict:
    """Gather location-specific environmental data"""
    result = research(
        EnvironmentReport,
        [current_aqi, current_weather, today_date_day],
        PROMPT,
        {"requirements": state.requirements},
        max_tool_calls=4,
    )
    return {"environmental_data": result["structured_response"].model_dump()}
