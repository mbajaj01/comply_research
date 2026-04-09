import json
from unittest.mock import MagicMock, patch

import pytest

import db
import scanner
import tools
from tools import ToolRegistry, ToolError, TOOL_SCHEMAS, TOOL_SCHEMAS_OPENAI


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()


@pytest.fixture
def registry():
    reddit = MagicMock()
    return ToolRegistry(reddit), reddit


# ---------------------------------------------------------------------------
# Tool schema structure
# ---------------------------------------------------------------------------

def test_all_five_tools_present():
    names = {t["name"] for t in TOOL_SCHEMAS}
    assert names == {
        "get_hot_posts", "search_reddit", "get_post_comments",
        "get_past_activity", "get_trending_topics",
    }


def test_each_schema_has_required_fields():
    for t in TOOL_SCHEMAS:
        assert "name" in t
        assert "description" in t
        assert "input_schema" in t
        assert t["input_schema"]["type"] == "object"
        assert "properties" in t["input_schema"]


def test_openai_schemas_wrapped_as_functions():
    for t in TOOL_SCHEMAS_OPENAI:
        assert t["type"] == "function"
        assert "function" in t
        assert t["function"]["name"] in {s["name"] for s in TOOL_SCHEMAS}


def test_tool_descriptions_are_non_empty():
    for t in TOOL_SCHEMAS:
        assert len(t["description"].strip()) > 10


# ---------------------------------------------------------------------------
# get_hot_posts
# ---------------------------------------------------------------------------

def test_get_hot_posts_delegates_to_scanner(registry):
    reg, reddit = registry
    expected = [{"id": "p1", "title": "T1", "body": "", "score": 10, "url": "u", "num_comments": 2, "subreddit": "SaaS"}]
    with patch.object(scanner, "fetch_hot", return_value=expected) as mock_fetch:
        result = reg.execute("get_hot_posts", {"subreddit": "SaaS", "limit": 5})
        mock_fetch.assert_called_once_with(reddit, "SaaS", 5)
    assert "p1" in result


def test_get_hot_posts_clamps_limit(registry):
    reg, reddit = registry
    with patch.object(scanner, "fetch_hot", return_value=[]) as mock_fetch:
        reg.execute("get_hot_posts", {"subreddit": "SaaS", "limit": 9999})
        _, _, limit = mock_fetch.call_args[0]
        assert limit <= 25


def test_get_hot_posts_uses_default_limit(registry):
    reg, reddit = registry
    with patch.object(scanner, "fetch_hot", return_value=[]) as mock_fetch:
        reg.execute("get_hot_posts", {"subreddit": "SaaS"})
        _, _, limit = mock_fetch.call_args[0]
        assert limit == 10


# ---------------------------------------------------------------------------
# search_reddit
# ---------------------------------------------------------------------------

def test_search_reddit_delegates_to_scanner(registry):
    reg, reddit = registry
    expected = [{"id": "p2", "title": "T2"}]
    with patch.object(scanner, "fetch_search", return_value=expected) as mock_fetch:
        result = reg.execute("search_reddit", {"subreddit": "SaaS", "query": "contracts", "limit": 3})
        mock_fetch.assert_called_once_with(reddit, "SaaS", "contracts", 3)
    assert "p2" in result


def test_search_reddit_clamps_limit(registry):
    reg, _ = registry
    with patch.object(scanner, "fetch_search", return_value=[]) as mock_fetch:
        reg.execute("search_reddit", {"subreddit": "SaaS", "query": "q", "limit": 999})
        limit = mock_fetch.call_args[0][3]
        assert limit <= 10


# ---------------------------------------------------------------------------
# get_post_comments
# ---------------------------------------------------------------------------

def test_get_post_comments_delegates_to_scanner(registry):
    reg, reddit = registry
    expected = [{"id": "c1", "body": "comment", "score": 5, "author": "u1"}]
    with patch.object(scanner, "fetch_comments", return_value=expected) as mock_fetch:
        result = reg.execute("get_post_comments", {"post_id": "post123", "limit": 5})
        mock_fetch.assert_called_once_with(reddit, "post123", 5)
    assert "c1" in result


def test_get_post_comments_clamps_limit(registry):
    reg, _ = registry
    with patch.object(scanner, "fetch_comments", return_value=[]) as mock_fetch:
        reg.execute("get_post_comments", {"post_id": "post123", "limit": 9999})
        limit = mock_fetch.call_args[0][2]
        assert limit <= 20


# ---------------------------------------------------------------------------
# get_past_activity
# ---------------------------------------------------------------------------

def test_get_past_activity_delegates_to_db(registry):
    reg, _ = registry
    db.log_activity(
        reddit_id="r1", thread_id="r1", item_type="post",
        subreddit="SaaS", thread_title="Test", thread_url="u",
        action="posted", ai_provider="anthropic", ai_model="model",
        draft_text="d", final_text="f",
    )
    result = reg.execute("get_past_activity", {"subreddit": "SaaS", "limit": 5})
    assert "r1" in result


def test_get_past_activity_clamps_limit(registry):
    reg, _ = registry
    with patch.object(db, "get_recent_activity", return_value=[]) as mock_db:
        reg.execute("get_past_activity", {"subreddit": "SaaS", "limit": 999})
        limit = mock_db.call_args[0][1]
        assert limit <= 20


# ---------------------------------------------------------------------------
# get_trending_topics
# ---------------------------------------------------------------------------

def test_get_trending_topics_returns_filtered_fields(registry):
    reg, reddit = registry
    full_posts = [
        {"id": "p1", "title": "Hot topic", "body": "long body...", "score": 50,
         "url": "u", "num_comments": 20, "subreddit": "SaaS"},
    ]
    with patch.object(scanner, "fetch_new", return_value=full_posts):
        result = reg.execute("get_trending_topics", {"subreddit": "SaaS"})
    parsed = json.loads(result)
    assert len(parsed) == 1
    assert "title" in parsed[0]
    assert "score" in parsed[0]
    assert "body" not in parsed[0]  # body should be stripped


def test_get_trending_topics_clamps_limit(registry):
    reg, _ = registry
    with patch.object(scanner, "fetch_new", return_value=[]) as mock_fetch:
        reg.execute("get_trending_topics", {"subreddit": "SaaS", "limit": 9999})
        limit = mock_fetch.call_args[0][2]
        assert limit <= 25


# ---------------------------------------------------------------------------
# Unknown tool
# ---------------------------------------------------------------------------

def test_unknown_tool_raises_tool_error(registry):
    reg, _ = registry
    with pytest.raises(ToolError, match="Unknown tool"):
        reg.execute("nonexistent_tool", {})


# ---------------------------------------------------------------------------
# Scanner error propagates as ToolError
# ---------------------------------------------------------------------------

def test_scanner_error_wrapped_as_tool_error(registry):
    reg, _ = registry
    with patch.object(scanner, "fetch_hot", side_effect=scanner.ScanError("Reddit down")):
        with pytest.raises(ToolError, match="get_hot_posts"):
            reg.execute("get_hot_posts", {"subreddit": "SaaS"})


# ---------------------------------------------------------------------------
# _format_result
# ---------------------------------------------------------------------------

def test_format_result_list_returns_json_string():
    result = tools._format_result([{"a": 1}])
    parsed = json.loads(result)
    assert parsed == [{"a": 1}]


def test_format_result_dict_returns_json_string():
    result = tools._format_result({"key": "val"})
    parsed = json.loads(result)
    assert parsed == {"key": "val"}


def test_format_result_string_returns_as_is():
    result = tools._format_result("plain text")
    assert result == "plain text"
