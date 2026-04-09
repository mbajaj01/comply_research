import logging
from datetime import datetime, timezone

import praw

import db
from config import SafetyConfig
from scanner import MatchedItem

logger = logging.getLogger(__name__)


class PostingError(Exception):
    pass


def post_reply(
    item: MatchedItem,
    text: str,
    reddit: praw.Reddit,
    safety_config: SafetyConfig,
    ai_provider: str,
    ai_model: str,
    draft_text: str,
    action: str = "posted",
) -> None:
    _check_safety(item.thread_id, item.subreddit, safety_config)

    try:
        if item.type == "post":
            reddit.submission(id=item.id).reply(text)
        elif item.type == "comment":
            reddit.comment(id=item.id).reply(text)
        else:
            raise PostingError(f"Unknown item type: {item.type!r}")
    except praw.exceptions.APIException as e:
        raise PostingError(f"Reddit API error replying to {item.id} in r/{item.subreddit}: {e}") from e

    db.log_activity(
        reddit_id=item.id,
        thread_id=item.thread_id,
        item_type=item.type,
        subreddit=item.subreddit,
        thread_title=item.title,
        thread_url=item.url,
        action=action,
        ai_provider=ai_provider,
        ai_model=ai_model,
        draft_text=draft_text,
        final_text=text,
    )
    logger.info("Posted reply to %s in r/%s", item.id, item.subreddit)


def post_new(
    subreddit: str,
    title: str,
    body: str,
    reddit: praw.Reddit,
    safety_config: SafetyConfig,
    whitelisted_subreddits: list[str],
    ai_provider: str,
    ai_model: str,
    draft_text: str,
) -> None:
    _check_whitelist(subreddit, whitelisted_subreddits)
    _check_daily_limit(safety_config)
    _check_min_gap(safety_config)

    try:
        submission = reddit.subreddit(subreddit).submit(title, selftext=body)
    except praw.exceptions.APIException as e:
        raise PostingError(f"Reddit API error submitting to r/{subreddit}: {e}") from e

    reddit_id = submission.id
    thread_url = f"https://reddit.com{submission.permalink}"

    log_id = db.log_activity(
        reddit_id=None,
        thread_id=None,
        item_type="new_post",
        subreddit=subreddit,
        thread_title=title,
        thread_url=None,
        action="posted",
        ai_provider=ai_provider,
        ai_model=ai_model,
        draft_text=draft_text,
        final_text=body,
    )
    db.update_log_after_post(log_id, reddit_id, thread_url)
    logger.info("Posted new submission to r/%s — %s", subreddit, reddit_id)


# ---------------------------------------------------------------------------
# Safety checks
# ---------------------------------------------------------------------------

def _check_safety(thread_id: str, subreddit: str, safety_config: SafetyConfig) -> None:
    _check_one_reply_per_thread(thread_id, subreddit)
    _check_daily_limit(safety_config)
    _check_min_gap(safety_config)


def _check_one_reply_per_thread(thread_id: str, subreddit: str) -> None:
    if db.has_replied_to_thread(thread_id):
        raise PostingError(
            f"Already replied to thread {thread_id} in r/{subreddit} — "
            "only one reply per thread is allowed"
        )


def _check_daily_limit(safety_config: SafetyConfig) -> None:
    count = db.count_posts_today()
    if count >= safety_config.max_daily_posts:
        raise PostingError(
            f"Daily post limit of {safety_config.max_daily_posts} reached "
            f"({count} posts today)"
        )


def _check_min_gap(safety_config: SafetyConfig) -> None:
    last = db.get_last_post_time()
    if last is None:
        return
    elapsed = (datetime.now(timezone.utc) - last).total_seconds()
    if elapsed < safety_config.min_post_gap_seconds:
        remaining = int(safety_config.min_post_gap_seconds - elapsed)
        raise PostingError(
            f"Minimum post gap not met — {remaining}s remaining before next post is allowed"
        )


def _check_whitelist(subreddit: str, whitelisted: list[str]) -> None:
    normalized = [s.lower() for s in whitelisted]
    if subreddit.lower() not in normalized:
        raise PostingError(
            f"r/{subreddit} is not in the configured subreddit whitelist"
        )
