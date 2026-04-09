import logging

import praw

import db
import scanner

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool schemas (passed to the LLM)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "get_hot_posts",
        "description": (
            "Fetch the current hot posts from a subreddit. "
            "Use this to understand what topics are trending and what kind of content performs well."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subreddit": {"type": "string", "description": "Subreddit name without r/ prefix"},
                "limit": {"type": "integer", "description": "Number of posts to fetch (max 25)", "default": 10},
            },
            "required": ["subreddit"],
        },
    },
    {
        "name": "search_reddit",
        "description": (
            "Search for posts within a subreddit matching a query. "
            "Use this to find existing discussions about a specific topic before drafting a post."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subreddit": {"type": "string", "description": "Subreddit name without r/ prefix"},
                "query": {"type": "string", "description": "Search query string"},
                "limit": {"type": "integer", "description": "Number of results to return (max 10)", "default": 5},
            },
            "required": ["subreddit", "query"],
        },
    },
    {
        "name": "get_post_comments",
        "description": (
            "Fetch the top comments on a specific Reddit post by its ID. "
            "Use this to understand how the community engages with a topic."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "post_id": {"type": "string", "description": "Reddit post ID (the short alphanumeric ID, not the full URL)"},
                "limit": {"type": "integer", "description": "Number of top comments to fetch (max 20)", "default": 10},
            },
            "required": ["post_id"],
        },
    },
    {
        "name": "get_past_activity",
        "description": (
            "Retrieve recent posts the agent has already made in a subreddit. "
            "Use this to avoid repeating topics or angles that have already been covered."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subreddit": {"type": "string", "description": "Subreddit name without r/ prefix"},
                "limit": {"type": "integer", "description": "Number of recent entries to return (max 20)", "default": 10},
            },
            "required": ["subreddit"],
        },
    },
    {
        "name": "get_trending_topics",
        "description": (
            "Fetch the titles of the most recent new posts in a subreddit. "
            "Use this to identify what topics the community is currently discussing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subreddit": {"type": "string", "description": "Subreddit name without r/ prefix"},
                "limit": {"type": "integer", "description": "Number of posts to fetch (max 25)", "default": 15},
            },
            "required": ["subreddit"],
        },
    },
]

# OpenAI-compatible tool schemas (function calling format)
TOOL_SCHEMAS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["input_schema"],
        },
    }
    for t in TOOL_SCHEMAS
]


# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------

class ToolRegistry:
    def __init__(self, reddit: praw.Reddit) -> None:
        self._reddit = reddit

    def execute(self, name: str, inputs: dict) -> str:
        logger.debug("Tool call: %s(%s)", name, inputs)
        try:
            result = self._dispatch(name, inputs)
            return _format_result(result)
        except Exception as e:
            raise ToolError(f"Tool {name!r} failed: {e}") from e

    def _dispatch(self, name: str, inputs: dict) -> object:
        if name == "get_hot_posts":
            limit = min(int(inputs.get("limit", 10)), 25)
            return scanner.fetch_hot(self._reddit, inputs["subreddit"], limit)

        if name == "search_reddit":
            limit = min(int(inputs.get("limit", 5)), 10)
            return scanner.fetch_search(self._reddit, inputs["subreddit"], inputs["query"], limit)

        if name == "get_post_comments":
            limit = min(int(inputs.get("limit", 10)), 20)
            return scanner.fetch_comments(self._reddit, inputs["post_id"], limit)

        if name == "get_past_activity":
            limit = min(int(inputs.get("limit", 10)), 20)
            return db.get_recent_activity(inputs["subreddit"], limit)

        if name == "get_trending_topics":
            limit = min(int(inputs.get("limit", 15)), 25)
            posts = scanner.fetch_new(self._reddit, inputs["subreddit"], limit)
            return [{"title": p["title"], "score": p["score"], "num_comments": p["num_comments"]} for p in posts]

        raise ToolError(f"Unknown tool: {name!r}")


def _format_result(result: object) -> str:
    import json
    if isinstance(result, (list, dict)):
        return json.dumps(result, ensure_ascii=False, indent=2)
    return str(result)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ToolError(Exception):
    pass
