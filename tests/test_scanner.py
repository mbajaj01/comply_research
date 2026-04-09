from unittest.mock import MagicMock, patch, PropertyMock

import pytest

import db
import scanner
from config import KeywordConfig, ScanConfig, SubredditEntry
from scanner import MatchedItem, ScanError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()


@pytest.fixture
def keyword_config():
    return KeywordConfig(
        must_match_any=["contract", "legal tech"],
        exclude_if_contains=["hiring", "job opening"],
    )


@pytest.fixture
def scan_config():
    return ScanConfig(
        poll_interval=300,
        post_limit=10,
        comment_limit=10,
        min_post_score=0,
        scan_posts=True,
        scan_comments=True,
    )


@pytest.fixture
def subreddit_entry():
    return SubredditEntry(name="legaltech", scan_posts=True, scan_comments=True)


def _make_post(id="abc", title="Contract management", selftext="Dealing with contracts", score=5, permalink="/r/legaltech/abc"):
    post = MagicMock()
    post.id = id
    post.title = title
    post.selftext = selftext
    post.score = score
    post.permalink = permalink
    return post


def _make_comment(id="xyz", body="Managing contracts is hard", score=3, permalink="/r/legaltech/xyz"):
    comment = MagicMock()
    comment.id = id
    comment.body = body
    comment.score = score
    comment.permalink = permalink
    comment.submission = MagicMock()
    comment.submission.title = "Parent post title"
    comment.submission.id = "parent123"
    return comment


def _make_reddit(posts=None, comments=None):
    reddit = MagicMock()
    sub = reddit.subreddit.return_value
    sub.new.return_value = iter(posts or [])
    sub.comments.return_value = iter(comments or [])
    return reddit


# ---------------------------------------------------------------------------
# Keyword matching
# ---------------------------------------------------------------------------

def test_matches_keywords_case_insensitive(keyword_config):
    assert scanner._matches_keywords("I use CONTRACT software", keyword_config)
    assert scanner._matches_keywords("LEGAL TECH is growing", keyword_config)


def test_matches_keywords_exact_substring(keyword_config):
    assert scanner._matches_keywords("I need contract help", keyword_config)


def test_matches_keywords_returns_false_when_no_match(keyword_config):
    assert not scanner._matches_keywords("completely unrelated post", keyword_config)


def test_matches_keywords_exclusion_overrides_match(keyword_config):
    assert not scanner._matches_keywords("contract hiring post", keyword_config)


def test_matches_keywords_exclusion_case_insensitive(keyword_config):
    assert not scanner._matches_keywords("Contract HIRING manager", keyword_config)


def test_matches_keywords_both_title_and_body_checked(keyword_config):
    # keyword only in body
    assert scanner._matches_keywords("Random title here contract software", keyword_config)


# ---------------------------------------------------------------------------
# scan() — post scanning
# ---------------------------------------------------------------------------

def test_scan_returns_matched_post(keyword_config, scan_config, subreddit_entry):
    post = _make_post()
    reddit = _make_reddit(posts=[post])
    items = scanner.scan(reddit, [subreddit_entry], keyword_config, scan_config)
    assert len(items) == 1
    assert items[0].id == "abc"
    assert items[0].type == "post"
    assert items[0].subreddit == "legaltech"
    assert items[0].thread_id == "abc"


def test_scan_marks_all_items_as_seen_regardless_of_match(keyword_config, scan_config, subreddit_entry):
    no_match_post = _make_post(id="nomatch", title="Unrelated", selftext="Unrelated content")
    reddit = _make_reddit(posts=[no_match_post])
    scanner.scan(reddit, [subreddit_entry], keyword_config, scan_config)
    assert db.is_seen("nomatch")


def test_scan_skips_already_seen_post(keyword_config, scan_config, subreddit_entry):
    post = _make_post()
    db.mark_seen("abc")
    reddit = _make_reddit(posts=[post])
    items = scanner.scan(reddit, [subreddit_entry], keyword_config, scan_config)
    assert len(items) == 0


def test_scan_skips_post_below_min_score(keyword_config, scan_config, subreddit_entry):
    scan_config = ScanConfig(
        poll_interval=300, post_limit=10, comment_limit=10,
        min_post_score=10, scan_posts=True, scan_comments=False,
    )
    post = _make_post(score=2)
    reddit = _make_reddit(posts=[post])
    items = scanner.scan(reddit, [subreddit_entry], keyword_config, scan_config)
    assert len(items) == 0


def test_scan_skips_non_matching_post(keyword_config, scan_config, subreddit_entry):
    post = _make_post(title="Nothing relevant", selftext="Just chatting")
    reddit = _make_reddit(posts=[post])
    items = scanner.scan(reddit, [subreddit_entry], keyword_config, scan_config)
    assert len(items) == 0


def test_scan_respects_per_subreddit_scan_posts_false(keyword_config, scan_config):
    entry = SubredditEntry(name="legaltech", scan_posts=False, scan_comments=False)
    post = _make_post()
    reddit = _make_reddit(posts=[post])
    items = scanner.scan(reddit, [entry], keyword_config, scan_config)
    assert len(items) == 0
    reddit.subreddit.return_value.new.assert_not_called()


def test_scan_matched_item_url_contains_permalink(keyword_config, scan_config, subreddit_entry):
    post = _make_post(permalink="/r/legaltech/comments/abc/title")
    reddit = _make_reddit(posts=[post])
    items = scanner.scan(reddit, [subreddit_entry], keyword_config, scan_config)
    assert "reddit.com" in items[0].url
    assert "legaltech" in items[0].url


# ---------------------------------------------------------------------------
# scan() — comment scanning
# ---------------------------------------------------------------------------

def test_scan_returns_matched_comment(keyword_config, scan_config, subreddit_entry):
    comment = _make_comment()
    reddit = _make_reddit(comments=[comment])
    entry = SubredditEntry(name="legaltech", scan_posts=False, scan_comments=True)
    items = scanner.scan(reddit, [entry], keyword_config, scan_config)
    assert len(items) == 1
    assert items[0].type == "comment"
    assert items[0].thread_id == "parent123"


def test_scan_skips_already_seen_comment(keyword_config, scan_config, subreddit_entry):
    comment = _make_comment()
    db.mark_seen("xyz")
    reddit = _make_reddit(comments=[comment])
    entry = SubredditEntry(name="legaltech", scan_posts=False, scan_comments=True)
    items = scanner.scan(reddit, [entry], keyword_config, scan_config)
    assert len(items) == 0


def test_scan_skips_non_matching_comment(keyword_config, scan_config):
    comment = _make_comment(body="Nothing about the topic")
    reddit = _make_reddit(comments=[comment])
    entry = SubredditEntry(name="legaltech", scan_posts=False, scan_comments=True)
    items = scanner.scan(reddit, [entry], keyword_config, scan_config)
    assert len(items) == 0


def test_scan_comment_marks_seen_regardless_of_match(keyword_config, scan_config):
    comment = _make_comment(id="unseen", body="No relevant content")
    reddit = _make_reddit(comments=[comment])
    entry = SubredditEntry(name="legaltech", scan_posts=False, scan_comments=True)
    scanner.scan(reddit, [entry], keyword_config, scan_config)
    assert db.is_seen("unseen")


# ---------------------------------------------------------------------------
# PRAW errors → ScanError
# ---------------------------------------------------------------------------

def test_scan_posts_praw_error_raises_scan_error(keyword_config, scan_config, subreddit_entry):
    reddit = MagicMock()
    reddit.subreddit.return_value.new.side_effect = Exception("PRAW error")
    with pytest.raises(ScanError, match="legaltech"):
        scanner.scan(reddit, [subreddit_entry], keyword_config, scan_config)


def test_scan_comments_praw_error_raises_scan_error(keyword_config, scan_config):
    entry = SubredditEntry(name="legaltech", scan_posts=False, scan_comments=True)
    reddit = MagicMock()
    reddit.subreddit.return_value.comments.side_effect = Exception("PRAW error")
    with pytest.raises(ScanError, match="legaltech"):
        scanner.scan(reddit, [entry], keyword_config, scan_config)


def test_scan_comment_parent_resolution_failure_raises(keyword_config, scan_config):
    comment = _make_comment()
    comment.submission = PropertyMock(side_effect=Exception("failed"))
    type(comment).submission = PropertyMock(side_effect=Exception("failed"))
    reddit = MagicMock()
    reddit.subreddit.return_value.comments.return_value = iter([comment])
    entry = SubredditEntry(name="legaltech", scan_posts=False, scan_comments=True)
    with pytest.raises(ScanError):
        scanner.scan(reddit, [entry], keyword_config, scan_config)


# ---------------------------------------------------------------------------
# fetch_* functions
# ---------------------------------------------------------------------------

def test_fetch_hot_returns_list_of_dicts():
    post = _make_post()
    post.num_comments = 5
    post.subreddit = MagicMock()
    post.subreddit.__str__ = lambda self: "legaltech"
    reddit = MagicMock()
    reddit.subreddit.return_value.hot.return_value = iter([post])
    results = scanner.fetch_hot(reddit, "legaltech", 5)
    assert isinstance(results, list)
    assert results[0]["id"] == "abc"
    assert results[0]["title"] == "Contract management"


def test_fetch_hot_praw_error_raises_scan_error():
    reddit = MagicMock()
    reddit.subreddit.return_value.hot.side_effect = Exception("network error")
    with pytest.raises(ScanError, match="legaltech"):
        scanner.fetch_hot(reddit, "legaltech", 5)


def test_fetch_search_returns_list_of_dicts():
    post = _make_post()
    post.num_comments = 3
    post.subreddit = MagicMock()
    post.subreddit.__str__ = lambda self: "legaltech"
    reddit = MagicMock()
    reddit.subreddit.return_value.search.return_value = iter([post])
    results = scanner.fetch_search(reddit, "legaltech", "contracts", 5)
    assert len(results) == 1
    assert results[0]["id"] == "abc"


def test_fetch_search_praw_error_raises_scan_error():
    reddit = MagicMock()
    reddit.subreddit.return_value.search.side_effect = Exception("error")
    with pytest.raises(ScanError, match="legaltech"):
        scanner.fetch_search(reddit, "legaltech", "query", 5)


def test_fetch_comments_returns_list_of_dicts():
    comment = MagicMock()
    comment.id = "c1"
    comment.body = "test body"
    comment.score = 10
    comment.author = MagicMock()
    comment.author.__str__ = lambda self: "user1"
    submission = MagicMock()
    submission.comments.list.return_value = [comment]
    submission.comments.replace_more = MagicMock()
    reddit = MagicMock()
    reddit.submission.return_value = submission
    results = scanner.fetch_comments(reddit, "post123", 5)
    assert len(results) == 1
    assert results[0]["id"] == "c1"
    assert results[0]["body"] == "test body"


def test_fetch_comments_deleted_author_shows_placeholder():
    comment = MagicMock()
    comment.id = "c1"
    comment.body = "body"
    comment.score = 1
    comment.author = None
    submission = MagicMock()
    submission.comments.list.return_value = [comment]
    submission.comments.replace_more = MagicMock()
    reddit = MagicMock()
    reddit.submission.return_value = submission
    results = scanner.fetch_comments(reddit, "post123", 5)
    assert results[0]["author"] == "[deleted]"


def test_fetch_comments_praw_error_raises_scan_error():
    reddit = MagicMock()
    reddit.submission.side_effect = Exception("error")
    with pytest.raises(ScanError, match="post123"):
        scanner.fetch_comments(reddit, "post123", 5)


def test_fetch_new_returns_list_of_dicts():
    post = _make_post()
    post.num_comments = 2
    post.subreddit = MagicMock()
    post.subreddit.__str__ = lambda self: "SaaS"
    reddit = MagicMock()
    reddit.subreddit.return_value.new.return_value = iter([post])
    results = scanner.fetch_new(reddit, "SaaS", 5)
    assert len(results) == 1
    assert results[0]["id"] == "abc"


def test_fetch_new_praw_error_raises_scan_error():
    reddit = MagicMock()
    reddit.subreddit.return_value.new.side_effect = Exception("error")
    with pytest.raises(ScanError, match="SaaS"):
        scanner.fetch_new(reddit, "SaaS", 5)
