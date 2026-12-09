"""Database SQLite untuk akun pengguna dan catatan belajar.

File database: data/focus.db (bisa diganti lewat env FOCUS_DB). Tabel dibuat otomatis.

    users       id, name, email (unik), password_hash, created_at
    sessions    token_hash, user_id, expires_at      (login disimpan sebagai cookie)
    study_logs  id, user_id, subject, minutes, text, created_at

Password tidak pernah disimpan apa adanya: yang disimpan hash PBKDF2-SHA256 dengan salt acak.
Token sesi juga hanya disimpan hash-nya.
"""
import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "data" / "focus.db"
PBKDF2_ITERATIONS = 200_000
SESSION_DAYS = 30

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS study_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    subject TEXT NOT NULL,
    minutes INTEGER NOT NULL,
    text TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_study_user ON study_logs(user_id, created_at);
"""


class EmailTaken(Exception):
    pass


def db_path():
    return Path(os.environ.get("FOCUS_DB", str(DEFAULT_PATH)))


@contextmanager
def connect():
    """Koneksi singkat: commit kalau berhasil, rollback kalau error, lalu selalu ditutup."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---- password & token ----

def hash_password(password, salt=None, iterations=PBKDF2_ITERATIONS):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return "pbkdf2_sha256$%d$%s$%s" % (iterations, salt.hex(), digest.hex())


def verify_password(password, stored):
    try:
        _, iterations, salt, digest = stored.split("$")
        expected = hash_password(password, bytes.fromhex(salt), int(iterations)).split("$")[3]
    except (ValueError, IndexError):
        return False
    return hmac.compare_digest(expected, digest)


def _token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _user_dict(row):
    return None if row is None else {"id": row["id"], "name": row["name"], "email": row["email"]}


# ---- users ----

def normalize_email(email):
    return email.strip().lower()


def create_user(name, email, password):
    with connect() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (name.strip(), normalize_email(email), hash_password(password), time.time()))
        except sqlite3.IntegrityError:
            raise EmailTaken(email)
        return {"id": cur.lastrowid, "name": name.strip(), "email": normalize_email(email)}


def authenticate(email, password):
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (normalize_email(email),)).fetchone()
    if row is None:
        hash_password(password)  # waktu respons sama, supaya tidak ketahuan email mana yang terdaftar
        return None
    return _user_dict(row) if verify_password(password, row["password_hash"]) else None


# ---- sessions ----

def create_session(user_id):
    token = secrets.token_urlsafe(32)
    with connect() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
        conn.execute("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                     (_token_hash(token), user_id, time.time() + SESSION_DAYS * 86400))
    return token


def user_for_token(token):
    if not token:
        return None
    with connect() as conn:
        row = conn.execute(
            "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token_hash = ? AND s.expires_at > ?", (_token_hash(token), time.time())).fetchone()
    return _user_dict(row)


def delete_session(token):
    if token:
        with connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


# ---- catatan belajar ----

def _entry_dict(row):
    return {"id": row["id"], "subject": row["subject"], "minutes": row["minutes"],
            "text": row["text"], "time": int(row["created_at"] * 1000)}


def add_study(user_id, subject, minutes, text=None):
    now = time.time()
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO study_logs (user_id, subject, minutes, text, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, subject or "lainnya", int(minutes), text, now))
        row = conn.execute("SELECT * FROM study_logs WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _entry_dict(row)


def list_study(user_id):
    with connect() as conn:
        rows = conn.execute("SELECT * FROM study_logs WHERE user_id = ? ORDER BY created_at, id",
                            (user_id,)).fetchall()
    return [_entry_dict(r) for r in rows]


def delete_study(user_id, entry_id):
    with connect() as conn:
        cur = conn.execute("DELETE FROM study_logs WHERE id = ? AND user_id = ?", (entry_id, user_id))
    return cur.rowcount > 0


def clear_study(user_id):
    with connect() as conn:
        conn.execute("DELETE FROM study_logs WHERE user_id = ?", (user_id,))
