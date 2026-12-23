from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from .llm_config import get_llm
from src.rag.retriever import get_retriever

# --- Outil de recherche documentaire ---
@tool
def search_documents(query: str) -> str:
    """Recherche dans les manuels SAN indexés pour répondre à une question technique."""
    retriever = get_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "Aucun document pertinent trouvé."
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "inconnu")
        page = doc.metadata.get("page", "?")
        results.append(f"[Source {i} - {source}, page {page}]\n{doc.page_content}")
    return "\n\n".join(results)

tools = [search_documents]

# --- État de l'agent ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

# --- Nœud de l'agent (LLM avec outils) ---
async def call_model(state: AgentState):
    llm = get_llm().bind_tools(tools)
    response = await llm.ainvoke(state["messages"])
    return {"messages": [response]}

# --- Construction du graphe ---
def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(tools))

    workflow.set_entry_point("agent")

    # Si l'agent décide d'appeler un outil, on va vers "tools", sinon on termine
    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return END

    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")

    return workflow.compile()

mainti_graph = build_graph()