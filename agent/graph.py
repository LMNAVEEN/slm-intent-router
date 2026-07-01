"""
LangGraph StateGraph for the intent-routing agent.

Flow:
  router node (SLM classifier)
    -> conditional edge on route label
    -> one of: code_tool | direct_answer | web_search | rag_tool
    -> END
"""
from typing import TypedDict
from langgraph.graph import StateGraph, END

from agent.router import load_router, run_router
from agent.nodes import code_tool_node, direct_answer_node, web_search_node, rag_tool_node


class AgentState(TypedDict):
    query: str
    route: str
    response: str
    router_latency_ms: float
    logits: dict  # {label: softmax_probability}


# Module-level model cache -- populated once on first invoke
_model = None
_tokenizer = None


def _ensure_model():
    global _model, _tokenizer
    if _model is None:
        _model, _tokenizer = load_router()


def router_node(state: AgentState) -> dict:
    """Classifies the query and populates route, latency, and per-class confidence."""
    _ensure_model()
    route, latency_ms, confidence = run_router(state["query"], _model, _tokenizer)
    return {
        "route": route,
        "router_latency_ms": latency_ms,
        "logits": confidence,
    }


def _route_selector(state: AgentState) -> str:
    """Conditional edge: returns the route string so LangGraph dispatches to the right node."""
    return state["route"]


def build_graph():
    """Build and compile the LangGraph StateGraph. Cache the result with @st.cache_resource."""
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("code_tool", code_tool_node)
    graph.add_node("direct_answer", direct_answer_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("rag_tool", rag_tool_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        _route_selector,
        {
            "code_tool": "code_tool",
            "direct_answer": "direct_answer",
            "web_search": "web_search",
            "rag_tool": "rag_tool",
        },
    )

    for node_name in ("code_tool", "direct_answer", "web_search", "rag_tool"):
        graph.add_edge(node_name, END)

    return graph.compile()
