from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import praw
import pytest

import db
import poster
from config import SafetyConfig
from poster import PostingError
from scanner import MatchedItem


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()


@pytest.fixture
def safety_config():
    return SafetyConfig(min_post_gap_seconds=60, max_daily_posts=10)


@pytest.fixture
def whitelist():
    return ["SaaS", "startups", "legaltech"]


@pytest.fixture
def post_item():
    return MatchedItem(
        id="abc123",
        type="post",
        title="Contract management help",
        body="We struggle with contracts",
        subreddit="SaaS",
        url="https://reddit.com/r/SaaS/abc",
        score=10,
        thread_id="abc123",
    )


@pytest.fixture
def comment_item():
    return MatchedItem(
        id="xyz789",
        type="comment",
        title="Parent post title",
        body="comment body",
        subreddit="SaaS",
        url="https://reddit.com/r/SaaS/xyz",
        score=3,
        thread_id="parent456",
    )


@pytest.fixture
def mock_reddit():
    reddit = MagicMock()
    reddit.submission.return_value.reply = MagicMock()
    reddit.comment.return_value.reply = MagicMock()
    submission = MagicMock()
    submission.id = "new123"
    submission.permalink = "/r/SaaS/comments/new123/title"
    reddit.subreddit.return_value.submit.return_value = submission
    return reddit


# ---------------------------------------------------------------------------
# post_reply — happy paths
# ---------------------------------------------------------------------------

def test_post_reply_to_submission_calls_praw(post_item, mock_reddit, safety_config):
    poster.post_reply(
        item=post_item, text="My reply", reddit=mock_reddit,
        safety_config=safety_config, ai_provider="anthropic",
        ai_model="claude-sonnet-4-6", draft_text="draft",
    )
    mock_reddit.submission.assert_called_once_with(id="abc123")
    mock_reddit.submission.return_value.reply.assert_called_once_with("My reply")


def test_post_reply_to_comment_calls_praw(comment_item, mock_reddit, safety_config):
    poster.post_reply(
        item=comment_item, text="My reply", reddit=mock_reddit,
        safety_config=safety_config, ai_provider="anthropic",
        ai_model="claude-sonnet-4-6", draft_text="draft",
    )
    mock_reddit.comment.assert_called_once_with(id="xyz789")
    mock_reddit.comment.return_value.reply.assert_called_once_with("My reply")


def test_post_reply_logs_to_db(post_item, mock_reddit, safety_config):
    poster.post_reply(
        item=post_item, text="final text", reddit=mock_reddit,
        safety_config=safety_config, ai_provider="anthropic",
        ai_model="claude-sonnet-4-6", draft_text="original draft",
    )
    rows = db.get_history(10)
    assert len(rows) == 1
    assert rows[0]["action"] == "posted"
    assert rows[0]["subreddit"] == "SaaS"


def test_post_reply_edited_posted_action_logged(post_item, mock_reddit, safety_config):
    poster.post_reply(
        item=post_item, text="edited", reddit=mock_reddit,
        safety_config=safety_config, ai_provider="anthropic",
        ai_model="claude-sonnet-4-6", draft_text="draft",
        action="edited_posted",
    )
    rows = db.get_history(10)
    assert rows[0]["action"] == "edited_posted"


# ---------------------------------------------------------------------------
# post_reply — safety checks
# ---------------------------------------------------------------------------

def test_post_reply_raises_if_already_replied_to_thread(post_item, mock_reddit, safety_config):
    db.log_activity(
        reddit_id="prev", thread_id="abc123", item_type="post",
        subreddit="SaaS", thread_title="T", action="posted",
        ai_provider="anthropic", ai_model="model", draft_text="d",
    )
    with pytest.raises(PostingError, match="Already replied"):
        poster.post_reply(
            item=post_item, text="reply", reddit=mock_reddit,
            safety_config=safety_config, ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


def test_post_reply_raises_if_daily_limit_reached(post_item, mock_reddit):
    safety = SafetyConfig(min_post_gap_seconds=0, max_daily_posts=2)
    for _ in range(2):
        db.log_activity(
            item_type="post", subreddit="SaaS", thread_title="T",
            action="posted", ai_provider="anthropic", ai_model="model", draft_text="d",
        )
    with pytest.raises(PostingError, match="Daily post limit"):
        poster.post_reply(
            item=post_item, text="reply", reddit=mock_reddit,
            safety_config=safety, ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


def test_post_reply_raises_if_min_gap_not_met(post_item, mock_reddit):
    safety = SafetyConfig(min_post_gap_seconds=3600, max_daily_posts=100)
    db.log_activity(
        item_type="post", subreddit="SaaS", thread_title="T",
        action="posted", ai_provider="anthropic", ai_model="model", draft_text="d",
    )
    with pytest.raises(PostingError, match="Minimum post gap"):
        poster.post_reply(
            item=post_item, text="reply", reddit=mock_reddit,
            safety_config=safety, ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


def test_post_reply_allows_when_gap_elapsed(post_item, mock_reddit):
    safety = SafetyConfig(min_post_gap_seconds=0, max_daily_posts=100)
    # Should not raise — no posts yet, gap=0
    poster.post_reply(
        item=post_item, text="reply", reddit=mock_reddit,
        safety_config=safety, ai_provider="anthropic",
        ai_model="model", draft_text="draft",
    )


def test_post_reply_raises_on_unknown_item_type(mock_reddit, safety_config):
    item = MatchedItem(
        id="x", type="unknown", title="T", body="B",
        subreddit="SaaS", url="u", score=1, thread_id="x",
    )
    with pytest.raises(PostingError, match="Unknown item type"):
        poster.post_reply(
            item=item, text="reply", reddit=mock_reddit,
            safety_config=safety_config, ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


def test_post_reply_wraps_praw_api_exception(post_item, safety_config):
    reddit = MagicMock()
    reddit.submission.return_value.reply.side_effect = praw.exceptions.APIException(
        error_type="RATELIMIT", message="too many requests", field=""
    )
    with pytest.raises(PostingError, match="Reddit API error"):
        poster.post_reply(
            item=post_item, text="reply", reddit=reddit,
            safety_config=safety_config, ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


# ---------------------------------------------------------------------------
# post_new — happy path
# ---------------------------------------------------------------------------

def test_post_new_calls_praw_submit(mock_reddit, safety_config, whitelist):
    poster.post_new(
        subreddit="SaaS", title="My Title", body="My Body",
        reddit=mock_reddit, safety_config=safety_config,
        whitelisted_subreddits=whitelist, ai_provider="anthropic",
        ai_model="claude-sonnet-4-6", draft_text="draft",
    )
    mock_reddit.subreddit.assert_called_with("SaaS")
    mock_reddit.subreddit.return_value.submit.assert_called_once_with("My Title", selftext="My Body")


def test_post_new_logs_to_db(mock_reddit, safety_config, whitelist):
    poster.post_new(
        subreddit="SaaS", title="My Title", body="My Body",
        reddit=mock_reddit, safety_config=safety_config,
        whitelisted_subreddits=whitelist, ai_provider="anthropic",
        ai_model="claude-sonnet-4-6", draft_text="draft",
    )
    rows = db.get_history(10)
    assert len(rows) == 1
    assert rows[0]["action"] == "posted"
    assert rows[0]["item_type"] == "new_post"


def test_post_new_updates_log_with_reddit_id_after_post(mock_reddit, safety_config, whitelist):
    import sqlite3
    poster.post_new(
        subreddit="SaaS", title="My Title", body="My Body",
        reddit=mock_reddit, safety_config=safety_config,
        whitelisted_subreddits=whitelist, ai_provider="anthropic",
        ai_model="claude-sonnet-4-6", draft_text="draft",
    )
    con = sqlite3.connect(db.DB_PATH)
    row = con.execute("SELECT reddit_id, thread_url FROM activity_log").fetchone()
    con.close()
    assert row[0] == "new123"
    assert "new123" in row[1]


# ---------------------------------------------------------------------------
# post_new — safety checks
# ---------------------------------------------------------------------------

def test_post_new_raises_if_subreddit_not_whitelisted(mock_reddit, safety_config):
    with pytest.raises(PostingError, match="whitelist"):
        poster.post_new(
            subreddit="AskReddit", title="T", body="B",
            reddit=mock_reddit, safety_config=safety_config,
            whitelisted_subreddits=["SaaS"], ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


def test_post_new_whitelist_check_is_case_insensitive(mock_reddit, safety_config):
    # "saas" should match "SaaS" in whitelist
    poster.post_new(
        subreddit="saas", title="T", body="B",
        reddit=mock_reddit, safety_config=safety_config,
        whitelisted_subreddits=["SaaS"], ai_provider="anthropic",
        ai_model="model", draft_text="draft",
    )


def test_post_new_raises_if_daily_limit_reached(mock_reddit, whitelist):
    safety = SafetyConfig(min_post_gap_seconds=0, max_daily_posts=1)
    db.log_activity(
        item_type="post", subreddit="SaaS", thread_title="T",
        action="posted", ai_provider="anthropic", ai_model="model", draft_text="d",
    )
    with pytest.raises(PostingError, match="Daily post limit"):
        poster.post_new(
            subreddit="SaaS", title="T", body="B",
            reddit=mock_reddit, safety_config=safety,
            whitelisted_subreddits=whitelist, ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


def test_post_new_wraps_praw_api_exception(safety_config, whitelist):
    reddit = MagicMock()
    reddit.subreddit.return_value.submit.side_effect = praw.exceptions.APIException(
        error_type="SUBREDDIT_NOTALLOWED", message="not allowed", field=""
    )
    with pytest.raises(PostingError, match="Reddit API error"):
        poster.post_new(
            subreddit="SaaS", title="T", body="B",
            reddit=reddit, safety_config=safety_config,
            whitelisted_subreddits=whitelist, ai_provider="anthropic",
            ai_model="model", draft_text="draft",
        )


# ---------------------------------------------------------------------------
# Safety check helpers — isolated
# ---------------------------------------------------------------------------

def test_check_daily_limit_passes_below_limit():
    safety = SafetyConfig(min_post_gap_seconds=0, max_daily_posts=5)
    for _ in range(4):
        db.log_activity(
            item_type="post", subreddit="S", thread_title="T",
            action="posted", ai_provider="a", ai_model="m", draft_text="d",
        )
    poster._check_daily_limit(safety)  # should not raise


def test_check_min_gap_passes_when_no_prior_posts():
    safety = SafetyConfig(min_post_gap_seconds=9999, max_daily_posts=100)
    poster._check_min_gap(safety)  # no prior posts → should not raise


def test_check_one_reply_per_thread_passes_for_new_thread():
    poster._check_one_reply_per_thread("brand_new_thread", "SaaS")  # should not raise


def test_check_one_reply_per_thread_raises_for_duplicate():
    db.log_activity(
        thread_id="t3_used", item_type="post", subreddit="SaaS",
        thread_title="T", action="posted", ai_provider="a", ai_model="m", draft_text="d",
    )
    with pytest.raises(PostingError, match="Already replied"):
        poster._check_one_reply_per_thread("t3_used", "SaaS")
