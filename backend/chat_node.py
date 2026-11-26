import os, time
from google import genai
from google.genai import types
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient
from backend.ingest import embed_texts, QDRANT_PATH

FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]

def chat_node(state: dict) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))

    messages = state["messages"]
    collection_name = state["collection_name"]
    last_msg = messages[-1]
    user_query = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    context_blocks = []
    retrieved_sources = []

    qdrant = QdrantClient(path=QDRANT_PATH)
    try:
        if qdrant.collection_exists(collection_name):
            query_vec = embed_texts([user_query])[0]
            results = qdrant.query_points(
                collection_name=collection_name,
                query=query_vec,
                limit=6,
            )
            for pt in results.points:
                payload = pt.payload or {}
                text = payload.get("text", "")
                src = payload.get("source", "Uploaded PDF")
                page = payload.get("page", "")
                label = f"{src} (p.{int(page)+1})" if page != "" else src
                retrieved_sources.append({"source": label, "snippet": text[:220]})
                context_blocks.append(f"[{label}]\n{text}")
    finally:
        qdrant.close()

    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "No PDF or document chunks indexed yet in this session."
    history_lines = []
    for m in messages[:-1]:
        m_type = getattr(m, "type", "")
        m_content = m.content if hasattr(m, "content") else str(m)
        role = "User" if m_type == "human" else "Assistant"
        history_lines.append(f"{role}: {m_content}")
    history_block = "\n".join(history_lines)

    prompt = (
        "Instructions: You are InfoBridge AI, a personal document and multimodal RAG assistant. "
        "Answer the user's questions clearly in structured bullet points using the provided PDF & Knowledge Context.\n\n"
        f"PDF & Knowledge Context:\n{context_text}\n\n"
        + (f"Conversation History:\n{history_block}\n\n" if history_block else "")
        + f"User Question: {user_query}"
    )

    last_err = None
    answer = ""
    for m_name in FALLBACK_MODELS:
        try:
            resp = client.models.generate_content(
                model=m_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1),
            )
            answer = resp.text or "No answer text returned."
            break
        except Exception as e:
            last_err = e
            time.sleep(0.5)
    else:
        raise RuntimeError(f"All Gemini models busy or failed: {last_err}")

    return {"messages": [AIMessage(content=answer)], "sources": retrieved_sources}
