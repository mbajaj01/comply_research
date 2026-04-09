import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone


DB_PATH = "agent.db"

_CREATE_SEEN = """
CREATE TABLE IF NOT EXISTS seen (
    id      TEXT PRIMARY KEY,
    seen_at TEXT NOT NULL
)
"""

_CREATE_ACTIVITY_LOG = """
CREATE TABLE IF NOT EXISTS activity_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    reddit_id    TEXT,
    thread_id    TEXT,
    item_type    TEXT NOT NULL,
    subreddit    TEXT NOT NULL,
    thread_title TEXT NOT NULL,
    thread_url   TEXT,
    action       TEXT NOT NULL,
    ai_provider  TEXT NOT NULL,
    ai_model     TEXT NOT NULL,
    draft_text   TEXT NOT NULL,
    final_text   TEXT,
    created_at   TEXT NOT NULL
)
"""


@contextmanager
def _conn():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    with _conn() as con:
        con.execute(_CREATE_SEEN)
        con.execute(_CREATE_ACTIVITY_LOG)


# ---------------------------------------------------------------------------
# seen table
# ---------------------------------------------------------------------------

def is_seen(reddit_id: str) -> bool:
    with _conn() as con:
        row = con.execute("SELECT 1 FROM seen WHERE id = ?", (reddit_id,)).fetchone()
        return row is not None


def mark_seen(reddit_id: str) -> None:
    with _conn() as con:
        con.execute(
            "INSERT OR IGNORE INTO seen (id, seen_at) VALUES (?, ?)",
            (reddit_id, _now()),
        )


# ---------------------------------------------------------------------------
# activity_log table
# ---------------------------------------------------------------------------

def log_activity(
    *,
    item_type: str,
    subreddit: str,
    thread_title: str,
    action: str,
    ai_provider: str,
    ai_model: str,
    draft_text: str,
    reddit_id: str | None = None,
    thread_id: str | None = None,
    thread_url: str | None = None,
    final_text: str | None = None,
) -> int:
    with _conn() as con:
        cur = con.execute(
            """
            INSERT INTO activity_log
                (reddit_id, thread_id, item_type, subreddit, thread_title,
                 thread_url, action, ai_provider, ai_model, draft_text, final_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                reddit_id, thread_id, item_type, subreddit, thread_title,
                thread_url, action, ai_provider, ai_model, draft_text, final_text, _now(),
            ),
        )
        return cur.lastrowid


def update_log_after_post(log_id: int, reddit_id: str, thread_url: str) -> None:
    """Update reddit_id and thread_url after a new_post is successfully submitted."""
    with _conn() as con:
        con.execute(
            "UPDATE activity_log SET reddit_id = ?, thread_url = ? WHERE id = ?",
            (reddit_id, thread_url, log_id),
        )


def has_replied_to_thread(thread_id: str) -> bool:
    with _conn() as con:
        row = con.execute(
            """
            SELECT 1 FROM activity_log
            WHERE thread_id = ? AND action IN ('posted', 'edited_posted')
            """,
            (thread_id,),
        ).fetchone()
        return row is not None


def get_last_post_time() -> datetime | None:
    with _conn() as con:
        row = con.execute(
            """
            SELECT created_at FROM activity_log
            WHERE action IN ('posted', 'edited_posted')
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return datetime.fromisoformat(row["created_at"])


def count_posts_today() -> int:
    today = datetime.now(timezone.utc).date().isoformat()
    with _conn() as con:
        row = con.execute(
            """
            SELECT COUNT(*) FROM activity_log
            WHERE action IN ('posted', 'edited_posted')
            AND created_at >= ?
            """,
            (today,),
        ).fetchone()
        return row[0]


def get_recent_activity(subreddit: str | None, limit: int) -> list[dict]:
    with _conn() as con:
        if subreddit:
            rows = con.execute(
                """
                SELECT reddit_id, thread_id, item_type, subreddit, thread_title,
                       thread_url, action, final_text, created_at
                FROM activity_log
                WHERE action IN ('posted', 'edited_posted')
                AND subreddit = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (subreddit, limit),
            ).fetchall()
        else:
            rows = con.execute(
                """
                SELECT reddit_id, thread_id, item_type, subreddit, thread_title,
                       thread_url, action, final_text, created_at
                FROM activity_log
                WHERE action IN ('posted', 'edited_posted')
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_history(limit: int) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            """
            SELECT reddit_id, item_type, subreddit, thread_title,
                   action, ai_model, created_at
            FROM activity_log
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
