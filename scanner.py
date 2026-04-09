import logging
from dataclasses import dataclass

import praw

import db
from config import KeywordConfig, RedditConfig, ScanConfig, SubredditEntry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class MatchedItem:
    id: str
    type: str          # "post" or "comment"
    title: str         # post title; for comments, the parent post title
    body: str          # post selftext or comment body
    subreddit: str
    url: str
    score: int
    thread_id: str     # the parent submission id (t3_xxxxx)


# ---------------------------------------------------------------------------
# PRAW instance
# ---------------------------------------------------------------------------

def build_reddit(reddit_config: RedditConfig) -> praw.Reddit:
    return praw.Reddit(
        client_id=reddit_config.client_id,
        client_secret=reddit_config.client_secret,
        username=reddit_config.username,
        password=reddit_config.password,
        user_agent=f"reddit-engagement-agent:v1 (by u/{reddit_config.username})",
    )


# ---------------------------------------------------------------------------
# Keyword matching
# ---------------------------------------------------------------------------

def _matches_keywords(text: str, keyword_config: KeywordConfig) -> bool:
    lower = text.lower()
    if any(kw.lower() in lower for kw in keyword_config.exclude_if_contains):
        return False
    return any(kw.lower() in lower for kw in keyword_config.must_match_any)


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

def scan(
    reddit: praw.Reddit,
    subreddits: list[SubredditEntry],
    keyword_config: KeywordConfig,
    scan_config: ScanConfig,
) -> list[MatchedItem]:
    matched: list[MatchedItem] = []

    for entry in subreddits:
        sub = reddit.subreddit(entry.name)

        if entry.scan_posts:
            matched.extend(
                _scan_posts(sub, entry.name, keyword_config, scan_config)
            )

        if entry.scan_comments:
            matched.extend(
                _scan_comments(sub, entry.name, keyword_config, scan_config)
            )

    logger.info("Scan complete — %d matched items across %d subreddits", len(matched), len(subreddits))
    return matched


def _scan_posts(
    sub: praw.models.Subreddit,
    subreddit_name: str,
    keyword_config: KeywordConfig,
    scan_config: ScanConfig,
) -> list[MatchedItem]:
    matched = []
    try:
        posts = sub.new(limit=scan_config.post_limit)
    except Exception as e:
        raise ScanError(f"Failed to fetch posts from r/{subreddit_name}: {e}") from e

    for post in posts:
        if db.is_seen(post.id):
            continue
        db.mark_seen(post.id)

        if post.score < scan_config.min_post_score:
            continue

        text = f"{post.title} {post.selftext}"
        if not _matches_keywords(text, keyword_config):
            continue

        matched.append(MatchedItem(
            id=post.id,
            type="post",
            title=post.title,
            body=post.selftext,
            subreddit=subreddit_name,
            url=f"https://reddit.com{post.permalink}",
            score=post.score,
            thread_id=post.id,
        ))
        logger.debug("Matched post %s in r/%s", post.id, subreddit_name)

    return matched


def _scan_comments(
    sub: praw.models.Subreddit,
    subreddit_name: str,
    keyword_config: KeywordConfig,
    scan_config: ScanConfig,
) -> list[MatchedItem]:
    matched = []
    try:
        comments = sub.comments(limit=scan_config.comment_limit)
    except Exception as e:
        raise ScanError(f"Failed to fetch comments from r/{subreddit_name}: {e}") from e

    for comment in comments:
        if db.is_seen(comment.id):
            continue
        db.mark_seen(comment.id)

        if not _matches_keywords(comment.body, keyword_config):
            continue

        try:
            submission = comment.submission
            title = submission.title
            thread_id = submission.id
            url = f"https://reddit.com{comment.permalink}"
        except Exception as e:
            raise ScanError(f"Failed to resolve parent submission for comment {comment.id}: {e}") from e

        matched.append(MatchedItem(
            id=comment.id,
            type="comment",
            title=title,
            body=comment.body,
            subreddit=subreddit_name,
            url=url,
            score=comment.score,
            thread_id=thread_id,
        ))
        logger.debug("Matched comment %s in r/%s", comment.id, subreddit_name)

    return matched


# ---------------------------------------------------------------------------
# PRAW read operations exposed for the Tool Registry
# ---------------------------------------------------------------------------

def fetch_hot(reddit: praw.Reddit, subreddit: str, limit: int) -> list[dict]:
    try:
        posts = reddit.subreddit(subreddit).hot(limit=limit)
        return [_post_to_dict(p) for p in posts]
    except Exception as e:
        raise ScanError(f"Failed to fetch hot posts from r/{subreddit}: {e}") from e


def fetch_search(reddit: praw.Reddit, subreddit: str, query: str, limit: int) -> list[dict]:
    try:
        posts = reddit.subreddit(subreddit).search(query, limit=limit, sort="relevance", time_filter="month")
        return [_post_to_dict(p) for p in posts]
    except Exception as e:
        raise ScanError(f"Failed to search r/{subreddit} for {query!r}: {e}") from e


def fetch_comments(reddit: praw.Reddit, post_id: str, limit: int) -> list[dict]:
    try:
        submission = reddit.submission(id=post_id)
        submission.comments.replace_more(limit=0)
        comments = submission.comments.list()[:limit]
        return [
            {
                "id": c.id,
                "body": c.body,
                "score": c.score,
                "author": str(c.author) if c.author else "[deleted]",
            }
            for c in comments
        ]
    except Exception as e:
        raise ScanError(f"Failed to fetch comments for post {post_id}: {e}") from e


def fetch_new(reddit: praw.Reddit, subreddit: str, limit: int) -> list[dict]:
    try:
        posts = reddit.subreddit(subreddit).new(limit=limit)
        return [_post_to_dict(p) for p in posts]
    except Exception as e:
        raise ScanError(f"Failed to fetch new posts from r/{subreddit}: {e}") from e


def _post_to_dict(post: praw.models.Submission) -> dict:
    return {
        "id": post.id,
        "title": post.title,
        "body": post.selftext[:500] if post.selftext else "",
        "score": post.score,
        "url": f"https://reddit.com{post.permalink}",
        "num_comments": post.num_comments,
        "subreddit": str(post.subreddit),
    }


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ScanError(Exception):
    pass
