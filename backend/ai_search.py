import os, time, requests
from google import genai
from google.genai import types

FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

def ask_general_ai(
    query: str,
    provider: str = "gemini",
    model: str | None = None,
    ollama_url: str | None = None,
    history: list[dict] | None = None,
) -> dict:
    provider_clean = (provider or "gemini").strip().lower()
    hist_lines = []
    for item in (history or [])[-8:]:
        role = "User" if item.get("role") == "user" else "Assistant"
        hist_lines.append(f"{role}: {item.get('content', '')}")
    history_block = "\n".join(hist_lines)
    base_prompt = (
        f"Conversation History:\n{history_block}\n\nUser Question: {query}"
        if history_block
        else query
    )

    if provider_clean == "ollama":
        base_url = (ollama_url or DEFAULT_OLLAMA_URL).rstrip("/")
        chosen_model = (model or DEFAULT_OLLAMA_MODEL).strip()
        resp = requests.post(
            f"{base_url}/api/generate",
            json={
                "model": chosen_model,
                "prompt": base_prompt,
                "system": "You are InfoBridge AI Search. Provide clear, accurate, well-structured answers.",
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        return {"answer": data.get("response", "No response from Ollama."), "provider": "ollama", "model": chosen_model}

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
    prompt = f"You are InfoBridge AI Search. Provide clear, accurate, well-structured answers.\n\n{base_prompt}"

    models_to_try = [model.strip()] + [m for m in FALLBACK_MODELS if m != model.strip()] if model else FALLBACK_MODELS
    last_err = None
    for m_name in models_to_try:
        try:
            resp = client.models.generate_content(
                model=m_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.3),
            )
            return {"answer": resp.text or "No response returned.", "provider": "gemini", "model": m_name}
        except Exception as e:
            last_err = e
            time.sleep(0.5)
    raise RuntimeError(f"All Gemini models busy or failed: {last_err}")
