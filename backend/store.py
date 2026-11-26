import sqlite3, hashlib, time, uuid

DB_PATH = "./infobridge_meta.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT DEFAULT 'Student / Researcher',
        organization TEXT DEFAULT 'Personal Workspace',
        bio TEXT DEFAULT '',
        workspace_name TEXT DEFAULT 'Personal Knowledge Vault',
        created_at REAL
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        mode TEXT DEFAULT 'PDF + Multimodal RAG',
        message_count INTEGER DEFAULT 0,
        updated_at REAL
    )""")
    conn.commit()
    conn.close()

def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode("utf-8")).hexdigest()

def _row_to_user(row) -> dict:
    return {
        "id": row[0],
        "name": row[1],
        "email": row[2],
        "role": row[3] or "Student / Researcher",
        "organization": row[4] or "Personal Workspace",
        "bio": row[5] or "",
        "workspace_name": row[6] or "Personal Knowledge Vault",
    }

def seed_default_users():
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    seed_accounts = [
        (
            "user_ananya_01",
            "Ananya Pantula",
            "ananya@infobridge.ai",
            hash_pw("demo1234"),
            "B.Tech IT • AI/ML Researcher",
            "Vignan's Institute of Engineering for Women",
            "Multimodal RAG, diffusion models, and RLHF.",
            "Ananya's Multimodal Vault",
            time.time() - 7200,
        ),
        
    ]
    for acc in seed_accounts:
        c.execute("SELECT id FROM users WHERE email = ?", (acc[2],))
        if not c.fetchone():
            c.execute(
                """INSERT INTO users
                   (id, name, email, password_hash, role, organization, bio, workspace_name, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                acc,
            )
    starter_sessions = [
        ("sess_pdf_qa", "user_ananya_01", "PDF Study & Q&A Session", "PDF + Multimodal RAG", 0, time.time() - 1800),
        ("sess_research_ai", "user_ananya_01", "Multimodal RAG Notes", "Document + Image RAG", 2, time.time() - 900),
        ("sess_purvika_01", "user_purvika_02", "Shared Project Docs", "PDF + Multimodal RAG", 0, time.time() - 600),
    ]
    c.executemany(
        "INSERT OR IGNORE INTO sessions (session_id, user_id, title, mode, message_count, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        starter_sessions,
    )
    conn.commit()
    conn.close()

def register_user(name: str, email: str, password: str, role: str = "Student / Researcher", organization: str = "Personal Workspace", bio: str = "", workspace_name: str | None = None) -> dict:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    uid = f"user_{uuid.uuid4().hex[:8]}"
    clean_email = email.lower().strip()
    vault = (workspace_name or f"{name.strip().split()[0]}'s Personal Vault").strip()
    try:
        c.execute(
            """INSERT INTO users
               (id, name, email, password_hash, role, organization, bio, workspace_name, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (uid, name.strip(), clean_email, hash_pw(password), role.strip(), organization.strip(), bio.strip(), vault, time.time()),
        )
        default_sess = f"sess_{uuid.uuid4().hex[:6]}"
        c.execute(
            "INSERT INTO sessions (session_id, user_id, title, mode, message_count, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (default_sess, uid, "PDF & Notes Session", "PDF + Multimodal RAG", 0, time.time()),
        )
        conn.commit()
        return {"id": uid, "name": name.strip(), "email": clean_email, "role": role.strip(), "organization": organization.strip(), "bio": bio.strip(), "workspace_name": vault}
    finally:
        conn.close()

def authenticate_user(email: str, password: str) -> dict | None:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, name, email, role, organization, bio, workspace_name FROM users WHERE email = ? AND password_hash = ?",
        (email.lower().strip(), hash_pw(password)),
    )
    row = c.fetchone()
    conn.close()
    return _row_to_user(row) if row else None

def update_user_profile(user_id: str, name: str, role: str, organization: str, bio: str, workspace_name: str) -> dict | None:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "UPDATE users SET name = ?, role = ?, organization = ?, bio = ?, workspace_name = ? WHERE id = ?",
        (name.strip(), role.strip(), organization.strip(), bio.strip(), workspace_name.strip(), user_id),
    )
    conn.commit()
    c.execute("SELECT id, name, email, role, organization, bio, workspace_name FROM users WHERE id = ?", (user_id,))
    row = c.fetchone()
    conn.close()
    return _row_to_user(row) if row else None

def get_user_sessions(user_id: str) -> list[dict]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT session_id, title, mode, message_count, updated_at FROM sessions WHERE user_id = ? ORDER BY updated_at DESC", (user_id,))
    rows = c.fetchall()
    conn.close()
    return [{"session_id": r[0], "title": r[1], "mode": r[2], "message_count": r[3], "updated_at": r[4]} for r in rows]

def upsert_session(session_id: str, user_id: str, title: str, mode: str, inc_messages: int = 0):
    init_db()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT message_count FROM sessions WHERE session_id = ?", (session_id,))
    row = c.fetchone()
    if row:
        c.execute("UPDATE sessions SET message_count = ?, updated_at = ?, mode = ? WHERE session_id = ?", (row[0] + inc_messages, time.time(), mode, session_id))
    else:
        c.execute("INSERT INTO sessions (session_id, user_id, title, mode, message_count, updated_at) VALUES (?, ?, ?, ?, ?, ?)", (session_id, user_id, title, mode, inc_messages, time.time()))
    conn.commit()
    conn.close()
