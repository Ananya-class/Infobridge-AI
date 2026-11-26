from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from backend.chat_node import chat_node
from backend.ingest import collection_for

class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    collection_name: str
    sources: list

workflow = StateGraph(GraphState)
workflow.add_node("assistant", chat_node)
workflow.set_entry_point("assistant")
workflow.add_edge("assistant", END)

graph_app = workflow.compile(checkpointer=MemorySaver())

def get_chatbot_response(query: str, session_id: str, github_mode: bool = False, user_id: str = "user_ananya_01") -> dict:
    workspace = collection_for(user_id, session_id, github_mode=github_mode)
    thread_id = f"{user_id}__{session_id}__{'gh' if github_mode else 'doc'}"
    res = graph_app.invoke(
        {"messages": [HumanMessage(content=query)], "collection_name": workspace, "sources": []},
        config={"configurable": {"thread_id": thread_id}},
    )
    return {"response": res["messages"][-1].content, "sources": res.get("sources", []), "collection": workspace}
