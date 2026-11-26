import os, shutil, tempfile
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.chatbot_service import get_chatbot_response
from backend.ai_search import ask_general_ai
from backend.ingest import ingest_file, ingest_github_repo, list_vector_db_records, seed_sample_vector_data
from backend.store import (
    seed_default_users,
    register_user,
    authenticate_user,
    update_user_profile,
    get_user_sessions,
    upsert_session,
)

app = FastAPI(title="InfoBridge AI Personal Multimodal RAG & AI Search")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
def on_startup():
    seed_default_users()
    seed_sample_vector_data()

class LoginRequest(BaseModel):
    email: str
    password: str

class SignupRequest(BaseModel):
    name: str
    email: str
    password: str
    role: str = "Student / Researcher"
    organization: str = "Personal Workspace"
    bio: str = ""
    workspace_name: str | None = None

class ProfileUpdateRequest(BaseModel):
    name: str
    role: str
    organization: str = ""
    bio: str = ""
    workspace_name: str

class SessionCreateRequest(BaseModel):
    user_id: str
    session_id: str
    title: str
    mode: str = "PDF + Multimodal RAG"

class ChatRequest(BaseModel):
    query: str
    session_id: str = "sess_pdf_qa"
    user_id: str = "user_ananya_01"
    github_mode: bool = False

class AiSearchRequest(BaseModel):
    query: str
    provider: str = "gemini"
    model: str | None = None
    ollama_url: str | None = None
    history: list[dict] = []

class GitHubRequest(BaseModel):
    repo_url: str
    branch: str = "main"
    session_id: str = "sess_pdf_qa"
    user_id: str = "user_ananya_01"

@app.post("/auth/login")
def login(req: LoginRequest):
    user = authenticate_user(req.email, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {"user": user, "sessions": get_user_sessions(user["id"])}

@app.post("/auth/signup")
def signup(req: SignupRequest):
    try:
        user = register_user(req.name, req.email, req.password, req.role, req.organization, req.bio, req.workspace_name)
        return {"user": user, "sessions": get_user_sessions(user["id"])}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Signup failed: {e}")

@app.put("/profile/{user_id}")
def edit_profile(user_id: str, req: ProfileUpdateRequest):
    updated = update_user_profile(user_id, req.name, req.role, req.organization, req.bio, req.workspace_name)
    if not updated:
        raise HTTPException(status_code=404, detail="User not found")
    return {"user": updated}

@app.get("/sessions/{user_id}")
def sessions(user_id: str):
    return {"sessions": get_user_sessions(user_id)}

@app.post("/sessions")
def create_session(req: SessionCreateRequest):
    upsert_session(req.session_id, req.user_id, req.title, req.mode, inc_messages=0)
    return {"sessions": get_user_sessions(req.user_id)}

@app.get("/vector-db")
def vector_db(user_id: str | None = None, scope: str = "user"):
    return list_vector_db_records(user_id if scope == "user" else None)

@app.post("/respond")
def respond(req: ChatRequest):
    try:
        mode_label = "GitHub Repository" if req.github_mode else "PDF + Multimodal RAG"
        upsert_session(req.session_id, req.user_id, f"Session ({req.session_id})", mode_label, inc_messages=2)
        return get_chatbot_response(req.query, req.session_id, req.github_mode, req.user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai-search")
def ai_search(req: AiSearchRequest):
    try:
        return ask_general_ai(
            query=req.query,
            provider=req.provider,
            model=req.model,
            ollama_url=req.ollama_url,
            history=req.history,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    session_id: str = Form("sess_pdf_qa"),
    user_id: str = Form("user_ananya_01"),
):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        info = ingest_file(tmp_path, file.filename, session_id, user_id)
        upsert_session(session_id, user_id, f"PDF: {file.filename}", "PDF + Multimodal RAG", inc_messages=0)
        return {"status": "success", "filename": file.filename, **info}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.post("/ingest-github")
def ingest_github(req: GitHubRequest):
    url = req.repo_url if req.repo_url.startswith("http") else f"https://github.com/{req.repo_url}.git"
    try:
        info = ingest_github_repo(url, req.branch, req.session_id, req.user_id)
        upsert_session(req.session_id, req.user_id, f"GitHub: {req.repo_url.split('/')[-1]}", "GitHub Repository", inc_messages=0)
        return {"status": "success", "repo": req.repo_url, **info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
