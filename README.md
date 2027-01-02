# AI Product Advisor

A chat assistant that helps you decide what to buy. Tell it what you need; it asks for anything missing, researches the market and returns up to three options with prices, running costs, source links and store links. Built for shoppers in India (prices in ₹).

> "I want an air purifier for my 12×18×9 ft room in Greater Noida under ₹10,000."

## How it works

```
analyze ──(missing details: ask)──> wait for your reply
   └──> environment -> technical -> market -> recommend
```

| Step | What it does |
|---|---|
| analyze | Reads the conversation, asks for budget or size if needed (at most twice) |
| environment | Checks air quality and weather when they matter |
| technical | Works out the specifications to look for, such as CADR |
| market | Searches the web for matching products; drops any without a searched source |
| recommend | Applies your budget, computes 3-year cost, ranks the top three, looks up a store page for each |

Built with LangGraph, LangChain, Gemini (`gemini-3.5-flash-lite`), Tavily search, OpenWeather, WAQI and Streamlit.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env    # then fill in the four API keys
uv run streamlit run app.py
```

To inspect the graph in LangGraph Studio: `uv run langgraph dev`. To run the tests (no keys needed): `uv run pytest`.

## Limitations

- Prices come from web search results and can be out of date or missing. Check the source before buying.
- Every follow-up question repeats the research.
- Chat memory is lost when the app restarts.

## Roadmap

- Product data from retailer APIs (Amazon, Flipkart)
- Review analysis and weighted scoring
- Saved preferences and cached product data
- Hosted deployment and monitoring
- Price trends, comparison charts, voice input
