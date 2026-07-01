import sqlite3
from datetime import datetime


DB_PATH = "tickets.db"


def init_ticket_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        category TEXT NOT NULL,
        priority TEXT NOT NULL,
        assigned_team TEXT NOT NULL,
        next_step TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()


def create_ticket(question: str, classification: dict) -> dict:
    init_ticket_db()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    created_at = datetime.utcnow().isoformat()
    status = "OPEN"

    cursor.execute(
        """
        INSERT INTO tickets (
            question,
            category,
            priority,
            assigned_team,
            next_step,
            status,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            question,
            classification["category"],
            classification["priority"],
            classification["assigned_team"],
            classification["next_step"],
            status,
            created_at,
        ),
    )

    ticket_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return {
        "ticket_id": ticket_id,
        "status": status,
        "created_at": created_at,
    }