
import asyncio
import logging
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .config import Settings
from .kb import KnowledgeBase
from .prompts import build_system_prompt
from .tools import build_tools
from .workspace import build_workspace_tools, workspace_rule

log = logging.getLogger(__name__)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_rounds: int


def build_graph(settings: Settings, kb: KnowledgeBase, checkpointer):
    llm = ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        top_p=settings.llm_top_p,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        max_retries=2,
        extra_body={
            "top_k": settings.llm_top_k,
            # Qwen3-Coder has no thinking mode; keep this False for it
            "chat_template_kwargs": {
                "enable_thinking": settings.llm_enable_thinking
            },
        },
    )

    kb_tools = build_tools(kb, settings)
    ws_tools = build_workspace_tools()
    tools_by_name = {tool.name: tool for tool in kb_tools + ws_tools}

    async def agent_node(
        state: AgentState,
        config: RunnableConfig,
    ) -> dict:
        cfg = config.get("configurable", {})
        use_kb = cfg.get("use_kb", True)
        root = cfg.get("workspace_root")

        books = await asyncio.to_thread(kb.catalog) if use_kb else []
        prompt = build_system_prompt(books, use_kb)
        if root:
            prompt += "\n\n" + workspace_rule(root)
        system = SystemMessage(content=prompt)

        history = trim_messages(
            state["messages"],
            max_tokens=settings.max_history_messages,
            token_counter=len,
            strategy="last",
            start_on="human",
            include_system=False,
        )

        # KB tools only with use_kb, file tools only with an open folder
        active = (kb_tools if use_kb else []) + (ws_tools if root else [])
        can_use_tools = (
            bool(active)
            and state.get("tool_rounds", 0) < settings.max_tool_rounds
        )

        model = llm.bind_tools(active) if can_use_tools else llm
        reply = await model.ainvoke([system, *history], config)

        return {"messages": [reply]}

    async def tools_node(
        state: AgentState,
        config: RunnableConfig,
    ) -> dict:
        last = state["messages"][-1]
        results: list[ToolMessage] = []

        for call in last.tool_calls:
            tool = tools_by_name.get(call["name"])

            if tool is None:
                results.append(
                    ToolMessage(
                        content=f"Unknown tool: {call['name']}",
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    )
                )
                continue

            try:
                results.append(await tool.ainvoke(call, config))
            except Exception as exc:
                log.warning(
                    "Tool %s failed: %s",
                    call["name"],
                    exc,
                )
                results.append(
                    ToolMessage(
                        content=f"Tool error: {exc}",
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    )
                )

        return {
            "messages": results,
            "tool_rounds": state.get("tool_rounds", 0) + 1,
        }

    def route(
        state: AgentState,
    ) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]

        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"

        return END

    builder = StateGraph(AgentState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route,
        {
            "tools": "tools",
            END: END,
        },
    )
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer)