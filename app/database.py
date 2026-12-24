import sqlite3
from pathlib import Path
from typing import Optional


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "app.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with get_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'processing',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL DEFAULT 'default',
                document_id INTEGER,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS knowledge_gaps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER,
                question TEXT NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                citations TEXT,
                faithfulness REAL NOT NULL DEFAULT 0,
                verdict TEXT NOT NULL,
                abstained INTEGER NOT NULL DEFAULT 0,
                retrieval_mode TEXT NOT NULL,
                top_page INTEGER,
                top_score REAL NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
            );
            """
        )

        # Auto-migrate existing app.db if messages table predates session_id
        columns = [
            row["name"]
            for row in connection.execute("PRAGMA table_info(messages)").fetchall()
        ]
        if "session_id" not in columns:
            connection.execute(
                "ALTER TABLE messages ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'"
            )


def create_document(filename: str, file_path: str) -> int:
    with get_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO documents (filename, file_path, status) VALUES (?, ?, 'processing')",
            (filename, file_path),
        )
        return int(cursor.lastrowid)


def update_document(document_id: int, page_count: int, chunk_count: int, status: str) -> None:
    with get_connection() as connection:
        connection.execute(
            "UPDATE documents SET page_count = ?, chunk_count = ?, status = ? WHERE id = ?",
            (page_count, chunk_count, status, document_id),
        )


def list_documents() -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM documents ORDER BY created_at DESC, id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def get_document(document_id: int) -> Optional[dict]:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        return dict(row) if row else None


def delete_document(document_id: int) -> bool:
    document = get_document(document_id)
    if not document:
        return False
    with get_connection() as connection:
        connection.execute("DELETE FROM interactions WHERE document_id = ?", (document_id,))
        connection.execute("DELETE FROM messages WHERE document_id = ?", (document_id,))
        connection.execute("DELETE FROM knowledge_gaps WHERE document_id = ?", (document_id,))
        connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    return True


def add_message(
    role: str,
    content: str,
    document_id: Optional[int] = None,
    sources: Optional[str] = None,
    session_id: str = "default",
) -> dict:
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO messages (session_id, document_id, role, content, sources)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, document_id, role, content, sources),
        )
        row = connection.execute(
            "SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return dict(row)


def list_messages(
    document_id: Optional[int] = None,
    session_id: Optional[str] = None,
) -> list[dict]:
    with get_connection() as connection:
        clauses = []
        params = []

        if document_id is not None:
            clauses.append("document_id = ?")
            params.append(document_id)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = connection.execute(
            f"SELECT * FROM messages{where_sql} ORDER BY created_at ASC, id ASC",
            tuple(params),
        ).fetchall()
        return [dict(row) for row in rows]


def get_recent_history(
    session_id: str = "default",
    document_id: Optional[int] = None,
    limit: int = 6,
) -> list[dict]:
    with get_connection() as connection:
        if document_id is None:
            rows = connection.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                )
                ORDER BY created_at ASC, id ASC
                """,
                (session_id, limit),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content, created_at
                    FROM messages
                    WHERE session_id = ? AND document_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                )
                ORDER BY created_at ASC, id ASC
                """,
                (session_id, document_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]


def add_knowledge_gap(document_id: Optional[int], question: str, reason: str) -> dict:
    with get_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO knowledge_gaps (document_id, question, reason) VALUES (?, ?, ?)",
            (document_id, question, reason),
        )
        row = connection.execute(
            "SELECT * FROM knowledge_gaps WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return dict(row)


def list_knowledge_gaps(document_id: Optional[int] = None) -> list[dict]:
    with get_connection() as connection:
        if document_id is None:
            rows = connection.execute(
                "SELECT * FROM knowledge_gaps ORDER BY created_at DESC, id DESC"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM knowledge_gaps WHERE document_id = ? ORDER BY created_at DESC, id DESC",
                (document_id,),
            ).fetchall()
        return [dict(row) for row in rows]


def add_interaction(
    document_id: Optional[int],
    question: str,
    answer: str,
    citations: str,
    faithfulness: float,
    verdict: str,
    abstained: bool,
    retrieval_mode: str,
    top_page: Optional[int],
    top_score: float,
    latency_ms: float,
) -> dict:
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO interactions (
                document_id, question, answer, citations, faithfulness, verdict,
                abstained, retrieval_mode, top_page, top_score, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                question,
                answer,
                citations,
                faithfulness,
                verdict,
                int(abstained),
                retrieval_mode,
                top_page,
                top_score,
                latency_ms,
            ),
        )
        row = connection.execute(
            "SELECT * FROM interactions WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return dict(row)


def get_analytics(document_id: Optional[int] = None) -> dict:
    with get_connection() as connection:
        document_filter = " WHERE document_id = ?" if document_id is not None else ""
        parameters = (document_id,) if document_id is not None else ()

        summary = connection.execute(
            f"""
            SELECT
                COUNT(*) AS total_queries,
                COALESCE(AVG(faithfulness), 0) AS average_faithfulness,
                COALESCE(SUM(abstained), 0) AS abstention_count
            FROM interactions
            {document_filter}
            """,
            parameters,
        ).fetchone()

        top_questions = connection.execute(
            f"""
            SELECT question, COUNT(*) AS count
            FROM interactions
            {document_filter}
            GROUP BY question
            ORDER BY count DESC, question ASC
            LIMIT 10
            """,
            parameters,
        ).fetchall()

        page_filter = document_filter
        abstention_filter = (
            " AND abstained = 1" if document_filter else " WHERE abstained = 1"
        )
        queried_pages = connection.execute(
            f"""
            SELECT top_page AS page, COUNT(*) AS count
            FROM interactions
            {page_filter}
            {" AND top_page IS NOT NULL" if document_filter else " WHERE top_page IS NOT NULL"}
            GROUP BY top_page
            ORDER BY count DESC
            LIMIT 10
            """,
            parameters,
        ).fetchall()

        abstained_pages = connection.execute(
            f"""
            SELECT top_page AS page, COUNT(*) AS count
            FROM interactions
            {page_filter}{abstention_filter}
            AND top_page IS NOT NULL
            GROUP BY top_page
            ORDER BY count DESC
            LIMIT 10
            """,
            parameters,
        ).fetchall()

        return {
            "total_queries": int(summary["total_queries"]),
            "average_faithfulness": round(float(summary["average_faithfulness"]), 4),
            "abstention_count": int(summary["abstention_count"]),
            "most_queried_questions": [dict(row) for row in top_questions],
            "most_queried_pages": [dict(row) for row in queried_pages],
            "most_abstained_pages": [dict(row) for row in abstained_pages],
        }