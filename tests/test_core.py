import importlib
import json

import requests
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from pydantic import BaseModel

from graph import builder
from src.models import ProductAdvisorState
from src.tools import calculator_tool, current_aqi, current_weather

orchestrator = importlib.import_module("src.agents.orchestrator")
research_module = importlib.import_module("src.agents.research")
environment = importlib.import_module("src.agents.env_research")
technical = importlib.import_module("src.agents.tech_research")
market = importlib.import_module("src.agents.market_research")
recommend = importlib.import_module("src.agents.recommend")


def test_calculator_does_maths_and_rejects_code():
    assert calculator_tool.invoke("(12*9*18)*5/2") == 4860.0
    for bad in ["__import__('os')", "().__class__", "9**9**9", "(-8)**(1/3)", "1/0", "'a'*3"]:
        assert calculator_tool.invoke(bad) == "Invalid expression"


def test_request_errors_do_not_leak_the_api_key(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("https://api.waqi.info/feed/x/?token=test-key")

    monkeypatch.setattr(requests, "get", fail)
    assert "test-key" not in str(current_aqi.invoke("x"))
    assert "test-key" not in str(current_weather.invoke("x"))


def test_shortlist_applies_budget_and_cost():
    cheap = {"price_inr": 9000, "annual_running_cost_inr": 1000}
    dear = {"price_inr": 20000, "annual_running_cost_inr": None}
    unknown = {"price_inr": None, "annual_running_cost_inr": 500}

    found, over = recommend.shortlist([cheap, dear, unknown], 10000)
    assert [p["total_cost_inr"] for p in found] == [12000, None] and not over
    assert recommend.shortlist([dear], 10000)[1] is True
    assert recommend.shortlist([], 10000) == ([], False)


class SearchingModel(BaseChatModel):
    """Searches for as long as it has a search tool, then answers."""
    tool_names: list = []

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kwargs):
        self.tool_names = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        name = "search" if "search" in self.tool_names else "Answer"
        args = {"q": "x"} if name == "search" else {"text": "done"}
        call = {"name": name, "args": args, "id": str(len(messages))}
        return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=[call]))])


def test_research_stops_searching_at_the_limit_and_still_answers(monkeypatch):
    class Answer(BaseModel):
        text: str

    @tool
    def search(q: str) -> str:
        """Search."""
        return "result"

    monkeypatch.setattr(research_module, "llm", SearchingModel())
    result = research_module.research(Answer, [search], "p", {}, max_tool_calls=2)

    assert result["structured_response"].text == "done"
    assert sum(isinstance(m, ToolMessage) and m.name == "search" for m in result["messages"]) == 2


class Stub:
    def __init__(self, *answers):
        self.answers = list(answers)

    def invoke(self, messages):
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def fake_research(schema, tools, prompt, context, max_tool_calls=6):
    listed = {"name": "A|B", "url": "https://shop.test/a", "price_inr": 9000}
    invented = {"name": "Invented", "url": "https://shop.test/never-searched"}
    data = {
        "EnvironmentReport": {"relevant": True, "summary": "AQI is high."},
        "TechnicalSpecs": {"specs": []},
        "Market": {"products": [listed, invented]},
    }[schema.__name__]
    search = ToolMessage(json.dumps({"results": [{"url": listed["url"]}]}), name="web_search_tool", tool_call_id="1")
    return {"structured_response": schema.model_validate(data), "messages": [search]}


def analysis(**fields):
    return orchestrator.Analysis(intent="product_request", product_type="air purifier", **fields)


def send(graph, text):
    return graph.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": "t"}})


def test_asks_for_missing_details_then_recommends(monkeypatch):
    monkeypatch.setattr(orchestrator, "structured_llm", Stub(
        analysis(ready=False, reply="Room size and budget?"),
        analysis(ready=True, budget_inr=10000),
    ))
    for module in (environment, technical, market):
        monkeypatch.setattr(module, "research", fake_research)
    monkeypatch.setattr(recommend, "store_link", lambda name: "https://www.amazon.in/x/dp/B1")
    monkeypatch.setattr(recommend, "structured_llm", Stub(
        recommend.Ranking(picks=[recommend.Pick(index=0, why="Fits."), recommend.Pick(index=7, why="?")])
    ))
    graph = builder.compile(checkpointer=InMemorySaver())

    first = send(graph, "I need an air purifier")
    assert first["messages"][-1].content == "Room size and budget?"
    assert first.get("available_products") is None

    second = send(graph, "12x18 room, under 10000")
    reply = second["messages"][-1].content
    assert "| 1 | A/B | ₹9,000 |" in reply and "Invented" not in reply
    assert "[store](<https://www.amazon.in/x/dp/B1>)" in reply
    assert len(second["messages"]) == 4


def test_stops_asking_after_two_rounds(monkeypatch):
    monkeypatch.setattr(orchestrator, "structured_llm", Stub(analysis(ready=False, reply="Budget?")))
    asked = [AIMessage("Budget?", name="clarify")] * 2
    state = orchestrator.ProductAdvisorState(messages=[HumanMessage("purifier"), *asked])
    assert orchestrator.analyze(state)["requirements"]["product_type"] == "air purifier"


def test_app_describes_what_each_step_found():
    from app import describe

    specs = {"specs": [{"name": "CADR", "value": "185", "reason": "room size"}]}
    assert describe({"technical_specs": specs}) == ["CADR: 185. Why: room size"]
    assert describe({"requirements": {"budget_inr": 10000, "assumptions": []}}) == ["budget inr: 10000"]
    assert describe({"requirements": None, "messages": []}) == []


def test_app_streams_tool_calls_from_inside_an_agent(monkeypatch):
    from app import activity

    class Answer(BaseModel):
        text: str

    @tool
    def web_search_tool(query: str) -> str:
        """Search."""
        return "result"

    class Model(SearchingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            searching = "web_search_tool" in self.tool_names
            name, args = ("web_search_tool", {"query": "purifiers"}) if searching else ("Answer", {"text": "ok"})
            call = {"name": name, "args": args, "id": str(len(messages))}
            return ChatResult(generations=[ChatGeneration(message=AIMessage("", tool_calls=[call]))])

    monkeypatch.setattr(research_module, "llm", Model())

    def node(state):
        research_module.research(Answer, [web_search_tool], "p", {}, max_tool_calls=1)
        return {}

    outer = StateGraph(ProductAdvisorState).add_node("market", node).add_edge(START, "market").compile()
    seen = []
    for namespace, update in outer.stream({}, stream_mode="updates", subgraphs=True):
        for values in update.values():
            seen += activity(values) if namespace else []
    assert seen == ["Searching: purifiers"]


def test_store_link_accepts_only_matching_product_pages(monkeypatch):
    stores = importlib.import_module("src.tools.store_links")
    good = "https://www.flipkart.com/acme-air-v2/p/itm1"
    bad = [
        "https://www.amazon.in/acme-air-v2/s?k=acme",
        "https://amazon.in.evil.test/acme-air-v2/dp/B1",
        "https://www.amazon.in/acme-air-v3/dp/B2",
        "https://www.amazon.in/acme-air-v2-replacement-filter/dp/B3",
    ]
    results = {"results": [{"url": u, "title": ""} for u in [*bad, good]]}
    monkeypatch.setattr(stores.tavily_client, "search", lambda *a, **k: results)
    assert stores.store_link("Acme Air V2") == good

    def fail(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(stores.tavily_client, "search", fail)
    assert stores.store_link("Acme Air V2") is None
