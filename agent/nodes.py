"""
Downstream nodes dispatched to by the router:
- code_tool:     Groq LLM as a coding assistant
- direct_answer: Groq LLM answering from its own knowledge
- web_search:    Tavily search -> Groq synthesizes answer from results
- rag_tool:      FAISS retrieval over internal KB docs -> Groq synthesis
"""
import os
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage, SystemMessage

from agent.rag_store import retrieve


def _get_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=os.environ["GROQ_API_KEY"],
        temperature=0.1,
    )


def code_tool_node(state: dict) -> dict:
    llm = _get_llm()
    messages = [
        SystemMessage(content=(
            "You are an expert software engineering assistant for Hexaware employees. "
            "Help the user write, debug, explain, or review code. "
            "Be concise and accurate. Include code examples with correct syntax."
        )),
        HumanMessage(content=state["query"]),
    ]
    response = llm.invoke(messages)
    return {"response": response.content}


def direct_answer_node(state: dict) -> dict:
    llm = _get_llm()
    messages = [
        SystemMessage(content=(
            "You are a helpful internal assistant for Hexaware employees. "
            "Answer the user's question clearly and concisely based on your knowledge. "
            "If you are uncertain, say so."
        )),
        HumanMessage(content=state["query"]),
    ]
    response = llm.invoke(messages)
    return {"response": response.content}


def web_search_node(state: dict) -> dict:
    try:
        # TavilySearchResults reads TAVILY_API_KEY from env automatically
        search_tool = TavilySearch(max_results=5)
        results = search_tool.invoke({"query": state["query"]})
        # TavilySearch returns {"results": [...]}
        results = results.get("results", results) if isinstance(results, dict) else results

        if not results:
            return {"response": "Web search returned no results for that query."}

        snippets = "\n\n".join(
            f"[Source: {r.get('url', 'unknown')}]\n{r.get('content', '')}"
            for r in results
        )
    except Exception as e:
        return {"response": f"Web search failed: {e}. Please check your TAVILY_API_KEY."}

    llm = _get_llm()
    messages = [
        SystemMessage(content=(
            "You are a helpful research assistant. "
            "Use the following web search results to answer the user's question. "
            "Cite the source URLs where relevant.\n\n"
            f"Search Results:\n{snippets}"
        )),
        HumanMessage(content=state["query"]),
    ]
    response = llm.invoke(messages)
    return {"response": response.content}


def rag_tool_node(state: dict) -> dict:
    docs = retrieve(state["query"], top_k=3)

    if not docs:
        return {"response": "No relevant internal documents found for that query."}

    context = "\n\n".join(
        f"[Doc: {d['title']}]\n{d['content']}"
        for d in docs
    )

    llm = _get_llm()
    messages = [
        SystemMessage(content=(
            "You are an internal knowledge assistant for Hexaware employees. "
            "Use the following internal documents to answer the user's question. "
            "Quote or reference the document titles when applicable. "
            "If the documents don't contain a clear answer, say so explicitly.\n\n"
            f"Internal Knowledge Base:\n{context}"
        )),
        HumanMessage(content=state["query"]),
    ]
    response = llm.invoke(messages)
    return {"response": response.content}
