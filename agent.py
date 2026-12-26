"""
agent.py
--------
Beginner-friendly LangGraph agent powered by Google Gemini.

How the graph works:
    START -> agent (Gemini decides whether to answer or call a NASA tool)
                |-- if Gemini requests a tool -> tools (runs tools.py) -> agent
                |-- if Gemini has a final answer -> END

That simple loop lets the agent fetch real NASA DONKI and NeoWs data before
answering questions like "Is anything dangerous for satellites this week?".
"""

from __future__ import annotations

import os
from datetime import date
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import NASA_TOOLS

# Load API keys and settings from .env.
load_dotenv()

# Default model name (can be overridden by setting GEMINI_MODEL in .env).
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class AgentState(TypedDict):
    """
    Shared state passed between nodes in the LangGraph workflow.

    `add_messages` tells LangGraph to append new messages to the list
    instead of overwriting previous ones.
    """

    messages: Annotated[list[AnyMessage], add_messages]


def get_gemini_api_key() -> str:
    """Read the Gemini API key from .env (supports GEMINI_API_KEY or GOOGLE_API_KEY)."""
    return (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )


def get_gemini_model() -> str:
    """Read the configured Gemini model name from .env."""
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def build_system_prompt() -> str:
    """Create the system instructions, including today's date for relative queries."""
    today_str = date.today().isoformat()
    return (
        f"You are a helpful, accurate space-weather and planetary-defense assistant. "
        f"Today's date is {today_str}.\n\n"
        "You have live tools connected to two NASA APIs:\n"
        "1. NASA DONKI (FLR) for solar flares.\n"
        "2. NASA NeoWs for Near-Earth Asteroids.\n\n"
        "Rules:\n"
        "- Always call the appropriate NASA tool(s) before answering questions about "
        "current, recent, or upcoming solar flares or asteroids. Never invent live numbers.\n"
        "- For broad questions like 'Is anything dangerous for satellites this week?', "
        "call `get_space_safety_overview`.\n"
        "- Keep answers clear and beginner-friendly. Use simple bullet points and bold "
        "key values (dates, flare classes like M2.1 or X1.0, miss distances in km and lunar distances).\n"
        "- Clearly distinguish risks: X-class and strong M-class solar flares directly "
        "affect satellites, GPS, and radio communications. Asteroids marked 'potentially hazardous' "
        "are labeled based on long-term orbital criteria—always state their actual miss distance "
        "and compare it to geostationary satellite orbit (about 35,786 km) or the Moon (about 384,400 km).\n"
        "- Write 'about' or 'approximately' instead of using the '~' symbol (two tildes in one "
        "paragraph render as strikethrough text in Markdown).\n"
        "- Note briefly when DONKI data covers past/observed flares (not long-term forecasts).\n"
        "- If a tool returns an error (for example, rate limits), explain it clearly and helpfully."
    )


def _extract_text(content: Any) -> str:
    """
    Safely convert a LangChain message's content into plain text.

    Depending on the Gemini model/SDK version, `content` can be either a plain
    string or a list of content blocks like [{'type': 'text', 'text': '...'}].
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content)


def build_agent():
    """Construct and compile the LangGraph StateGraph agent."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY in .env. Please copy .env.example to .env "
            "and add your key from https://aistudio.google.com/"
        )

    model_name = get_gemini_model()

    # Initialize Gemini and attach our NASA tools so it can decide when to call them.
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.2,
    )
    llm_with_tools = llm.bind_tools(NASA_TOOLS)

    def agent_node(state: AgentState) -> dict[str, list[AnyMessage]]:
        """Send the system prompt + conversation history to Gemini."""
        system_message = SystemMessage(content=build_system_prompt())
        response = llm_with_tools.invoke([system_message] + state["messages"])
        return {"messages": [response]}

    # ToolNode automatically executes any tool calls that Gemini requests.
    tool_node = ToolNode(NASA_TOOLS)

    # Wire up the graph nodes and edges.
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "agent")
    # tools_condition routes to "tools" if the LLM asked to call a tool, or END if done.
    workflow.add_conditional_edges("agent", tools_condition)
    # After running tools, loop back to Gemini so it can explain the results.
    workflow.add_edge("tools", "agent")

    # InMemorySaver remembers conversation history per thread_id while the app runs.
    memory = InMemorySaver()
    return workflow.compile(checkpointer=memory)


# Cache the compiled agent so we don't rebuild the graph on every chat message.
_COMPILED_AGENT = None


def get_agent():
    """Return the shared compiled LangGraph agent (creating it on first use)."""
    global _COMPILED_AGENT
    if _COMPILED_AGENT is None:
        _COMPILED_AGENT = build_agent()
    return _COMPILED_AGENT


def ask_agent(question: str, thread_id: str = "streamlit-session") -> dict[str, Any]:
    """
    Ask the LangGraph agent a question and return its answer + tools used.

    Returns:
        {
            "answer": "<assistant reply text>",
            "tools_used": ["get_space_safety_overview", ...]
        }
    """
    agent = get_agent()
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": thread_id}},
    )

    messages: list[AnyMessage] = result.get("messages", [])

    # Look only at messages generated AFTER the most recent user message
    # so "tools_used" accurately reflects the current turn.
    last_human_idx = 0
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    turn_messages = messages[last_human_idx + 1 :]
    tools_used: list[str] = []
    for msg in turn_messages:
        if isinstance(msg, ToolMessage) and msg.name:
            if msg.name not in tools_used:
                tools_used.append(msg.name)

    final_answer = _extract_text(messages[-1].content) if messages else ""
    return {
        "answer": final_answer or "I couldn't generate a response. Please try again.",
        "tools_used": tools_used,
    }


if __name__ == "__main__":
    # Quick command-line test: run `python agent.py` after filling in .env.
    test_question = "Is anything dangerous for satellites this week?"
    print(f"Question: {test_question}\n")
    output = ask_agent(test_question, thread_id="cli-test")
    print("Tools used:", output["tools_used"])
    print("\nAnswer:\n", output["answer"])
