import sqlite3
from datetime import datetime

DB_PATH = "projects.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT,
            script TEXT,
            video_path TEXT,
            srt_path TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_project(topic, script, video_path, srt_path):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO projects (topic, script, video_path, srt_path, created_at) VALUES (?, ?, ?, ?, ?)",
        (topic, script, video_path, srt_path, datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()


def list_projects():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM projects ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]
