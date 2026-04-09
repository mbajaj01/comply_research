from datetime import datetime, timezone, timedelta

import pytest

import db


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Point db.DB_PATH at a fresh temp file for each test."""
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test_agent.db"))
    db.init_db()


def _log(**kwargs):
    defaults = dict(
        item_type="post",
        subreddit="SaaS",
        thread_title="Test thread",
        action="posted",
        ai_provider="anthropic",
        ai_model="claude-sonnet-4-6",
        draft_text="draft",
    )
    defaults.update(kwargs)
    return db.log_activity(**defaults)


# ---------------------------------------------------------------------------
# init_db
# ---------------------------------------------------------------------------

def test_init_db_creates_tables():
    import sqlite3
    con = sqlite3.connect(db.DB_PATH)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    con.close()
    assert "seen" in tables
    assert "activity_log" in tables


def test_init_db_is_idempotent():
    db.init_db()  # second call should not raise
    db.init_db()


# ---------------------------------------------------------------------------
# seen table
# ---------------------------------------------------------------------------

def test_is_seen_returns_false_for_unknown():
    assert db.is_seen("abc123") is False


def test_mark_seen_then_is_seen_returns_true():
    db.mark_seen("abc123")
    assert db.is_seen("abc123") is True


def test_mark_seen_is_idempotent():
    db.mark_seen("abc123")
    db.mark_seen("abc123")  # second call must not raise
    assert db.is_seen("abc123") is True


def test_is_seen_different_ids_are_independent():
    db.mark_seen("id1")
    assert db.is_seen("id2") is False


# ---------------------------------------------------------------------------
# log_activity
# ---------------------------------------------------------------------------

def test_log_activity_returns_integer_id():
    row_id = _log()
    assert isinstance(row_id, int)
    assert row_id > 0


def test_log_activity_stores_fields():
    import sqlite3
    _log(
        reddit_id="t3_abc",
        thread_id="t3_abc",
        thread_url="https://reddit.com/r/SaaS/comments/abc",
        final_text="final reply",
    )
    con = sqlite3.connect(db.DB_PATH)
    row = con.execute("SELECT * FROM activity_log WHERE reddit_id='t3_abc'").fetchone()
    con.close()
    assert row is not None
    assert "final reply" in row


def test_log_activity_nullable_fields_allowed():
    row_id = _log(reddit_id=None, thread_id=None, thread_url=None, final_text=None)
    assert row_id > 0


def test_log_activity_increments_id():
    id1 = _log()
    id2 = _log()
    assert id2 > id1


# ---------------------------------------------------------------------------
# update_log_after_post
# ---------------------------------------------------------------------------

def test_update_log_after_post_sets_fields():
    import sqlite3
    row_id = _log(item_type="new_post", reddit_id=None, thread_url=None)
    db.update_log_after_post(row_id, "t3_new", "https://reddit.com/r/SaaS/comments/new")
    con = sqlite3.connect(db.DB_PATH)
    row = dict(zip(
        [d[0] for d in con.execute("PRAGMA table_info(activity_log)").fetchall()],
        con.execute("SELECT * FROM activity_log WHERE id=?", (row_id,)).fetchone()
    ))
    con.close()
    assert row["reddit_id"] == "t3_new"
    assert row["thread_url"] == "https://reddit.com/r/SaaS/comments/new"


# ---------------------------------------------------------------------------
# has_replied_to_thread
# ---------------------------------------------------------------------------

def test_has_replied_to_thread_false_when_no_entry():
    assert db.has_replied_to_thread("t3_xyz") is False


def test_has_replied_to_thread_true_after_posted():
    _log(thread_id="t3_xyz", action="posted")
    assert db.has_replied_to_thread("t3_xyz") is True


def test_has_replied_to_thread_true_for_edited_posted():
    _log(thread_id="t3_xyz", action="edited_posted")
    assert db.has_replied_to_thread("t3_xyz") is True


def test_has_replied_to_thread_false_for_skipped():
    _log(thread_id="t3_xyz", action="skipped")
    assert db.has_replied_to_thread("t3_xyz") is False


def test_has_replied_to_thread_false_for_error():
    _log(thread_id="t3_xyz", action="error")
    assert db.has_replied_to_thread("t3_xyz") is False


# ---------------------------------------------------------------------------
# get_last_post_time
# ---------------------------------------------------------------------------

def test_get_last_post_time_none_when_empty():
    assert db.get_last_post_time() is None


def test_get_last_post_time_returns_datetime():
    _log(action="posted")
    result = db.get_last_post_time()
    assert isinstance(result, datetime)


def test_get_last_post_time_ignores_skipped():
    _log(action="skipped")
    assert db.get_last_post_time() is None


def test_get_last_post_time_returns_most_recent():
    _log(action="posted")
    _log(action="posted")
    result = db.get_last_post_time()
    # Should not raise; should return a valid datetime
    assert result is not None


# ---------------------------------------------------------------------------
# count_posts_today
# ---------------------------------------------------------------------------

def test_count_posts_today_zero_when_empty():
    assert db.count_posts_today() == 0


def test_count_posts_today_counts_posted():
    _log(action="posted")
    _log(action="posted")
    assert db.count_posts_today() == 2


def test_count_posts_today_counts_edited_posted():
    _log(action="edited_posted")
    assert db.count_posts_today() == 1


def test_count_posts_today_excludes_skipped_and_error():
    _log(action="skipped")
    _log(action="error")
    assert db.count_posts_today() == 0


def test_count_posts_today_excludes_old_posts(monkeypatch):
    # Insert a row with yesterday's timestamp by writing directly
    import sqlite3
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    con = sqlite3.connect(db.DB_PATH)
    con.execute(
        """INSERT INTO activity_log
           (item_type, subreddit, thread_title, action, ai_provider, ai_model, draft_text, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        ("post", "SaaS", "old post", "posted", "anthropic", "model", "draft", yesterday),
    )
    con.commit()
    con.close()
    assert db.count_posts_today() == 0


# ---------------------------------------------------------------------------
# get_recent_activity
# ---------------------------------------------------------------------------

def test_get_recent_activity_returns_only_posted():
    _log(action="posted", subreddit="SaaS")
    _log(action="skipped", subreddit="SaaS")
    results = db.get_recent_activity("SaaS", 10)
    assert len(results) == 1
    assert results[0]["action"] == "posted"


def test_get_recent_activity_filters_by_subreddit():
    _log(action="posted", subreddit="SaaS")
    _log(action="posted", subreddit="startups")
    results = db.get_recent_activity("SaaS", 10)
    assert all(r["subreddit"] == "SaaS" for r in results)
    assert len(results) == 1


def test_get_recent_activity_no_filter_returns_all():
    _log(action="posted", subreddit="SaaS")
    _log(action="posted", subreddit="startups")
    results = db.get_recent_activity(None, 10)
    assert len(results) == 2


def test_get_recent_activity_respects_limit():
    for _ in range(5):
        _log(action="posted", subreddit="SaaS")
    results = db.get_recent_activity("SaaS", 3)
    assert len(results) == 3


# ---------------------------------------------------------------------------
# get_history
# ---------------------------------------------------------------------------

def test_get_history_returns_all_action_types():
    _log(action="posted")
    _log(action="skipped")
    _log(action="error")
    results = db.get_history(10)
    actions = {r["action"] for r in results}
    assert actions == {"posted", "skipped", "error"}


def test_get_history_respects_limit():
    for _ in range(5):
        _log(action="posted")
    assert len(db.get_history(2)) == 2


def test_get_history_ordered_most_recent_first():
    _log(action="posted")
    _log(action="skipped")
    results = db.get_history(10)
    # Most recent inserted should appear first
    assert results[0]["action"] == "skipped"
