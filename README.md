# InfoBridge AI — Personal Multimodal RAG & AI Search
website: https://infobridge-ai.netlify.app/

Personal multimodal Retrieval-Augmented Generation (RAG) and general AI search assistant built with FastAPI, Qdrant, LangChain, Gemini (`google-genai`), and Ollama.

## Features
- **PDF, Image & Document RAG:** Session-scoped Qdrant vector collections for PDFs, CSVs, text files, and image-to-text descriptions.
- **GitHub Repository Explorer:** Clones public repositories, indexes source code files into Qdrant, and answers codebase questions.
- **General AI Search:** Open-ended Q&A supporting Gemini API (`v1beta` with automatic model fallback) and local Ollama models.
- **Multi-User & Session Persistence:** SQLite-backed user profiles and session tracking.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Set your API key: `export GEMINI_API_KEY="your_api_key"`
3. Start the backend: `uvicorn backend.main:app --host 0.0.0.0 --port 8006`
4. Serve `infobridge_ui.html` on port `3000` and connect the backend URL.
