import logging
import time
import uuid

import streamlit as st
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from graph import builder

STEPS = {
    "analyze": "Read your request",
    "environment": "Checked local conditions",
    "technical": "Worked out the specs you need",
    "market": "Searched for products",
    "recommend": "Ranked the options",
}

# research tool name -> (what to show, which argument)
ACTIVITY = {
    "web_search_tool": ("Searching", "query"),
    "calculator_tool": ("Calculating", "expression"),
    "current_aqi": ("Checking air quality", "location"),
    "current_weather": ("Checking weather", "location"),
}


def activity(values: dict | None) -> list[str]:
    """The tool calls a research agent has just asked for."""
    lines = []
    for message in (values or {}).get("messages", []):
        for call in getattr(message, "tool_calls", []):
            if call["name"] in ACTIVITY:
                label, argument = ACTIVITY[call["name"]]
                lines.append(f"{label}: {call['args'].get(argument, '')}")
    return lines


def typed(text: str):
    # the reply is built by code, so there are no model tokens to stream: reveal it line by line
    for line in text.splitlines(keepends=True):
        yield line
        time.sleep(0.05)


def describe(values: dict) -> list[str]:
    """What a step found or decided, as plain text lines."""
    lines = []
    for key, value in (values.get("requirements") or {}).items():
        if value:
            value = ", ".join(value) if isinstance(value, list) else value
            lines.append(f"{key.replace('_', ' ')}: {value}")
    environment = values.get("environmental_data") or {}
    if environment.get("relevant"):
        lines.append(environment["summary"])
    for spec in (values.get("technical_specs") or {}).get("specs", []):
        lines.append(f"{spec['name']}: {spec['value']}. Why: {spec['reason']}")
    for product in values.get("available_products") or []:
        lines.append(f"Considered: {product['name']}")
    return lines


@st.cache_resource
def get_graph():
    return builder.compile(checkpointer=InMemorySaver())


st.title("Product Advisor")
st.session_state.setdefault("thread_id", str(uuid.uuid4()))
st.session_state.setdefault("history", [])

for role, text, details in st.session_state.history:
    with st.chat_message(role):
        if details:
            with st.expander("How I got there"):
                st.text("\n".join(details))  # plain text: it comes from web pages and the model
        st.markdown(text)

if query := st.chat_input("e.g. Air purifier for a 12x18 ft room in Greater Noida under ₹10,000"):
    st.session_state.history.append(("user", query, []))
    st.chat_message("user").markdown(query)

    with st.chat_message("assistant"):
        reply = None
        details = []
        try:
            with st.status("Working on it...") as status:
                for namespace, update in get_graph().stream(
                    {"messages": [HumanMessage(query)]},
                    {"configurable": {"thread_id": st.session_state.thread_id}},
                    stream_mode="updates",
                    subgraphs=True,  # also report what happens inside the research agents
                ):
                    for node, values in update.items():
                        if namespace:  # inside an agent: show its tool calls live
                            for line in activity(values):
                                status.text(line)
                                details.append(f"  {line}")
                            continue
                        step = STEPS.get(node, node)
                        found = describe(values)
                        status.write(step)
                        if found:
                            status.text("\n".join(found))
                        details += [step, *(f"  {line}" for line in found), ""]
                        if values.get("messages"):
                            reply = values["messages"][-1].content
                status.update(label="How I got there", state="complete")
        except Exception:
            logging.exception("Advisor run failed")
            reply = "Something went wrong while researching that. Check the terminal log and try again."
        st.write_stream(typed(reply))
    st.session_state.history.append(("assistant", reply, details))
