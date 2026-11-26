import os, mimetypes, shutil, tempfile, time
from git import Repo
from google import genai
from google.genai import types
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

QDRANT_PATH = "./qdrant_data"
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

def get_genai_client():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if key:
        return genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1beta"))
    return genai.Client(http_options=types.HttpOptions(api_version="v1beta"))

def collection_for(user_id: str, session_id: str, github_mode: bool = False) -> str:
    safe_u = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in (user_id or "default_user"))
    safe_s = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in (session_id or "default_session"))
    suffix = "_github" if github_mode else ""
    return f"u_{safe_u}__{safe_s}{suffix}"

def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = get_genai_client()
    vectors = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = client.models.embed_content(model=EMBED_MODEL, contents=batch)
        for emb in res.embeddings:
            vectors.append(list(emb.values))
    return vectors

def _store_documents(docs: list[Document], collection_name: str, owner_user_id: str, session_id: str) -> int:
    chunks = splitter.split_documents(docs)
    if not chunks:
        return 0
    texts = [c.page_content for c in chunks]
    vectors = embed_texts(texts)
    dim = len(vectors[0])

    qdrant = QdrantClient(path=QDRANT_PATH)
    try:
        if not qdrant.collection_exists(collection_name):
            qdrant.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        existing_count = qdrant.count(collection_name=collection_name, exact=True).count
        points = [
            PointStruct(
                id=existing_count + idx + 1,
                vector=vec,
                payload={
                    "text": chunk.page_content,
                    "owner_user_id": owner_user_id,
                    "session": session_id,
                    "indexed_at": time.strftime("%Y-%m-%d %H:%M"),
                    **chunk.metadata,
                },
            )
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        qdrant.upsert(collection_name=collection_name, points=points)
    finally:
        qdrant.close()
    return len(chunks)

def seed_sample_vector_data():
    col = collection_for("user_ananya_01", "sess_research_ai", False)
    qdrant = QdrantClient(path=QDRANT_PATH)
    exists = qdrant.collection_exists(col)
    qdrant.close()
    if exists:
        return
    _store_documents(
        [
            Document(
                page_content="InfoBridge AI supports uploading PDFs, images, and GitHub code into session-scoped Qdrant collections and answering questions grounded in retrieved chunks.",
                metadata={"source": "InfoBridge_Starter_Guide.pdf", "type": "document"},
            )
        ],
        col,
        "user_ananya_01",
        "sess_research_ai",
    )

def list_vector_db_records(user_id: str | None = None) -> dict:
    qdrant = QdrantClient(path=QDRANT_PATH)
    collections_data = []
    all_records = []
    prefix = f"u_{user_id}__" if user_id else None
    try:
        cols = qdrant.get_collections().collections
        for col in cols:
            cname = col.name
            if prefix and not cname.startswith(prefix):
                continue
            info = qdrant.get_collection(cname)
            count = qdrant.count(collection_name=cname, exact=True).count
            dim = info.config.params.vectors.size if hasattr(info.config.params.vectors, "size") else 3072
            collections_data.append({"collection": cname, "vectors_count": count, "dimension": dim})
            scrolled, _ = qdrant.scroll(collection_name=cname, limit=100, with_payload=True, with_vectors=False)
            for pt in scrolled:
                payload = pt.payload or {}
                all_records.append({
                    "id": pt.id,
                    "collection": cname,
                    "session": payload.get("session", cname),
                    "source": payload.get("source", "Unknown"),
                    "page": payload.get("page", ""),
                    "type": payload.get("type", "document"),
                    "indexed_at": payload.get("indexed_at", "Seeded"),
                    "snippet": payload.get("text", "")[:260],
                })
    finally:
        qdrant.close()
    return {"collections": collections_data, "records": all_records, "total_vectors": len(all_records)}

def ingest_file(file_path: str, filename: str, session_id: str, user_id: str = "user_ananya_01") -> dict:
    ext = os.path.splitext(filename)[1].lower()
    col = collection_for(user_id, session_id, github_mode=False)
    client = get_genai_client()
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        mime_type = mimetypes.guess_type(filename)[0] or "image/png"
        with open(file_path, "rb") as img_f:
            img_bytes = img_f.read()
        resp = client.models.generate_content(
            model=CHAT_MODEL,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                "Describe this diagram or image clearly, including all text, labels, and flow steps.",
            ],
            config=types.GenerateContentConfig(temperature=0),
        )
        summary = resp.text or ""
        doc = Document(page_content=f"[Image: {filename}]\n{summary}", metadata={"source": filename, "type": "image"})
        chunks = _store_documents([doc], col, user_id, session_id)
        return {"chunks": chunks, "summary": summary, "type": "image", "collection": col}

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".csv":
        loader = CSVLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")

    docs = loader.load()
    for d in docs:
        d.metadata["source"] = filename
        d.metadata["type"] = "pdf" if ext == ".pdf" else "document"
    chunks = _store_documents(docs, col, user_id, session_id)
    preview = " ".join(d.page_content for d in docs[:2])[:450] if docs else ""
    return {"chunks": chunks, "pages": len(docs), "summary": preview, "type": "pdf" if ext == ".pdf" else "document", "collection": col}

def ingest_github_repo(repo_url: str, branch: str, session_id: str, user_id: str = "user_ananya_01") -> dict:
    temp_dir = tempfile.mkdtemp()
    allowed = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".cpp", ".md", ".txt", ".json"}
    docs = []
    readme = ""
    col = collection_for(user_id, session_id, github_mode=True)
    try:
        Repo.clone_from(repo_url, temp_dir, branch=branch, depth=1)
        for root, _, files in os.walk(temp_dir):
            if ".git" in root:
                continue
            for file in files:
                if os.path.splitext(file)[1].lower() in allowed:
                    path = os.path.join(root, file)
                    rel = os.path.relpath(path, temp_dir)
                    try:
                        loaded = TextLoader(path, encoding="utf-8").load()
                        for d in loaded:
                            d.metadata["source"] = rel
                            d.metadata["type"] = "github"
                        if file.lower() == "readme.md":
                            readme = loaded[0].page_content[:800]
                        docs.extend(loaded)
                    except Exception:
                        pass
        chunks = _store_documents(docs, col, user_id, session_id)
        return {"chunks": chunks, "files_indexed": len(docs), "readme_preview": readme, "collection": col}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
