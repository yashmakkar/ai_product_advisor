# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A chat product advisor for shoppers in India (prices in ₹), built as a portfolio demo on LangChain/LangGraph 1.x. `README.md` covers usage; its "Roadmap" section lists what is deliberately not built. Air purifiers, laptops and washing machines are the categories to check changes against, so keep prompts and schemas category-neutral.

## Commands

```bash
uv sync
uv run pytest                                          # offline, dummy keys
uv run pytest tests/test_core.py -k shortlist          # one test
uv run streamlit run app.py                            # chat UI
uv run langgraph dev                                   # graph "agent" from graph.py
uv run python -m src.tools.calculator_tool             # one tool standalone
```

No linter is configured. `.env` (see `.env.example`) needs all four keys: `src/utils/config.py` validates them at import time, so importing nearly anything under `src` fails without them.

## Architecture

`graph.py` wires `analyze → environment → technical → market → recommend`. `analyze` either replies to the user and ends, or sets `state.requirements`, which is what routes to research. `graph.py` exports `builder` (compiled with an in-memory checkpointer by `app.py`) and `graph` (no checkpointer, for the dev server).

- `ProductAdvisorState` (`src/models/states.py`): each node returns a partial update. `messages` holds only the user's turns and the advisor's replies; research tool traffic stays inside the agents.
- AI message `name` is meaningful: `analyze` counts `clarify` messages since the last `recommend` to cap questioning at two rounds.
- The three research nodes go through `research()` in `src/agents/research.py`, which returns a Pydantic `structured_response` and caps tool calls by withholding the tools. LangChain's `ToolCallLimitMiddleware` is not used because it ends the run before the structured answer.
- Numbers shown to the user must come from code, not the ranking model: `recommend.py` computes costs, applies the budget and renders the table; the LLM only returns product indexes and reasons.
- `market_research.py` drops products whose URL did not appear in a search result.
- Web search text is untrusted. Keep tools free of code execution, never return raw `requests` errors (they contain API keys), and escape web text before rendering.

Tests stub the LLM and `research()`; modules are loaded with `importlib` in `tests/test_core.py`.
