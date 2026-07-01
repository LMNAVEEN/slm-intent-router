"""
Streamlit UI for the Hexaware GenAI Assistant.

What it shows:
  - Which category the SLM router picked (with colored badge)
  - Routing latency in ms (ties back to the project's latency benchmark story)
  - Final response from the dispatched node
  - Expandable section: raw softmax confidence per class
"""
import os
import streamlit as st
from dotenv import load_dotenv

# Load .env before any agent imports so API keys are in os.environ
load_dotenv()

from agent.graph import build_graph          # noqa: E402 -- must come after load_dotenv
from agent.mlflow_tracker import log_query  # noqa: E402


st.set_page_config(
    page_title="Hexaware GenAI Assistant",
    page_icon="🤖",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading SLM router from HuggingFace & building RAG index...")
def get_agent():
    """
    Build the compiled LangGraph agent once per Streamlit process.
    The SLM (~0.5B) and sentence-transformer (~80MB) are downloaded on first run,
    then cached to disk by HuggingFace/sentence-transformers for subsequent runs.
    """
    return build_graph()


# Visual config for each route label
ROUTE_META = {
    "code_tool":     {"label": "💻 Code Assistant",       "color": "#1f77b4"},
    "direct_answer": {"label": "💬 Direct Answer",         "color": "#2ca02c"},
    "web_search":    {"label": "🔍 Web Search",            "color": "#ff7f0e"},
    "rag_tool":      {"label": "📂 Internal Knowledge",    "color": "#9467bd"},
}

# ── Page header ──────────────────────────────────────────────────────────────
st.title("🤖 Hexaware GenAI Assistant")
st.caption(
    "Fine-tuned Qwen2.5-0.5B intent router (95.3% test accuracy, ~110ms latency) "
    "dispatches to the right tool: code assistant · direct answer · web search · internal knowledge base."
)

st.divider()

# ── Input ─────────────────────────────────────────────────────────────────────
query = st.text_area(
    "Ask me anything:",
    height=100,
    placeholder=(
        "e.g.  How do I reset my VPN password?\n"
        "      Write a Python function to parse JSON from a REST API.\n"
        "      What is the capital of France?\n"
        "      What are the latest AI announcements this week?"
    ),
)

submitted = st.button("Submit", type="primary", use_container_width=True)

# ── Agent invocation & results ─────────────────────────────────────────────
if submitted and query.strip():
    agent = get_agent()

    with st.spinner("Routing query and generating response..."):
        result = agent.invoke({"query": query.strip()})

    # Log this query to MLflow (non-blocking; failures don't crash the UI)
    try:
        log_query(query.strip(), result)
    except Exception:
        pass

    route = result.get("route", "unknown")
    latency_ms = result.get("router_latency_ms", 0.0)
    response = result.get("response", "No response generated.")
    logits = result.get("logits", {})

    meta = ROUTE_META.get(route, {"label": route, "color": "#888888"})

    # ── Route badge + latency metric ─────────────────────────────────────
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(
            f'<span style="background:{meta["color"]};color:white;'
            f'padding:5px 14px;border-radius:14px;font-weight:bold;font-size:1rem;">'
            f'{meta["label"]}</span>',
            unsafe_allow_html=True,
        )
    with col2:
        st.metric(label="Router latency", value=f"{latency_ms:.1f} ms")

    st.divider()

    # ── Final response ────────────────────────────────────────────────────
    st.markdown("### Response")
    st.write(response)

    # ── Confidence breakdown (collapsible) ───────────────────────────────
    if logits:
        with st.expander("Router confidence — raw SLM softmax output"):
            st.caption(
                "These are the softmax probabilities from the SLM's classification head. "
                "The highest bar is the chosen route."
            )
            for label, prob in sorted(logits.items(), key=lambda x: -x[1]):
                bar_meta = ROUTE_META.get(label, {"label": label})
                st.progress(prob, text=f"{bar_meta['label']}: {prob:.1%}")

elif submitted and not query.strip():
    st.warning("Please enter a query before submitting.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: `naveenllama007/qwen2.5-0.5b-intent-router` · "
    "Downstream LLM: Groq llama-3.3-70b-versatile · "
    "Web search: Tavily · RAG: FAISS + all-MiniLM-L6-v2"
)
