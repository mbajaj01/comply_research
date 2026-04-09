import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


class ConfigError(Exception):
    pass


# ---------------------------------------------------------------------------
# Prompt types
# ---------------------------------------------------------------------------

@dataclass
class AssembledPrompt:
    system: str
    instructions: str
    output_format: str
    tool_use_guidance: str | None = None


# ---------------------------------------------------------------------------
# Internal loaders
# ---------------------------------------------------------------------------

def _require_env(key: str) -> str:
    value = os.environ.get(key, "").strip()
    if not value:
        raise ConfigError(f"{key} is required but not set in .env")
    return value


def _optional_env(key: str, default: str) -> str:
    return os.environ.get(key, default).strip() or default


def _load_json_file(path: str, label: str) -> dict | list:
    if not os.path.exists(path):
        raise ConfigError(f"{label} not found at path: {path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{label} is not valid JSON: {e}") from e


def _assemble_system(base: dict) -> str:
    parts = [base["system_prompt"].strip()]
    tone_rules = base.get("tone_rules", [])
    if tone_rules:
        parts.append("Tone rules:\n" + "\n".join(f"- {r}" for r in tone_rules))
    never_do = base.get("never_do", [])
    if never_do:
        parts.append("Never do:\n" + "\n".join(f"- {r}" for r in never_do))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Reddit config
# ---------------------------------------------------------------------------

@dataclass
class RedditConfig:
    client_id: str
    client_secret: str
    username: str
    password: str


def load_reddit_config() -> RedditConfig:
    return RedditConfig(
        client_id=_require_env("REDDIT_CLIENT_ID"),
        client_secret=_require_env("REDDIT_CLIENT_SECRET"),
        username=_require_env("REDDIT_USERNAME"),
        password=_require_env("REDDIT_PASSWORD"),
    )


# ---------------------------------------------------------------------------
# AI config
# ---------------------------------------------------------------------------

@dataclass
class AIConfig:
    provider: str
    model: str
    openai_api_key: str
    anthropic_api_key: str


def load_ai_config() -> AIConfig:
    provider = _optional_env("AI_PROVIDER", "anthropic").lower()
    if provider not in ("openai", "anthropic"):
        raise ConfigError(f"AI_PROVIDER must be 'openai' or 'anthropic', got: {provider!r}")

    model = _require_env("AI_MODEL")

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()

    if provider == "openai" and not openai_key:
        raise ConfigError("OPENAI_API_KEY is required when AI_PROVIDER=openai")
    if provider == "anthropic" and not anthropic_key:
        raise ConfigError("ANTHROPIC_API_KEY is required when AI_PROVIDER=anthropic")

    return AIConfig(
        provider=provider,
        model=model,
        openai_api_key=openai_key,
        anthropic_api_key=anthropic_key,
    )


# ---------------------------------------------------------------------------
# Telegram config
# ---------------------------------------------------------------------------

@dataclass
class TelegramConfig:
    token: str
    chat_id: str


def load_telegram_config() -> TelegramConfig:
    return TelegramConfig(
        token=_require_env("TELEGRAM_TOKEN"),
        chat_id=_require_env("TELEGRAM_CHAT_ID"),
    )


# ---------------------------------------------------------------------------
# Scan config
# ---------------------------------------------------------------------------

@dataclass
class ScanConfig:
    poll_interval: int
    post_limit: int
    comment_limit: int
    min_post_score: int
    scan_posts: bool
    scan_comments: bool


def load_scan_config() -> ScanConfig:
    def _bool(key: str, default: str) -> bool:
        return _optional_env(key, default).lower() in ("true", "1", "yes")

    return ScanConfig(
        poll_interval=int(_optional_env("POLL_INTERVAL", "300")),
        post_limit=int(_optional_env("POST_LIMIT", "25")),
        comment_limit=int(_optional_env("COMMENT_LIMIT", "50")),
        min_post_score=int(_optional_env("MIN_POST_SCORE", "0")),
        scan_posts=_bool("SCAN_POSTS", "true"),
        scan_comments=_bool("SCAN_COMMENTS", "true"),
    )


# ---------------------------------------------------------------------------
# Safety config
# ---------------------------------------------------------------------------

@dataclass
class SafetyConfig:
    min_post_gap_seconds: int
    max_daily_posts: int


def load_safety_config() -> SafetyConfig:
    return SafetyConfig(
        min_post_gap_seconds=int(_optional_env("MIN_POST_GAP_SECONDS", "600")),
        max_daily_posts=int(_optional_env("MAX_DAILY_POSTS", "20")),
    )


# ---------------------------------------------------------------------------
# Agentic config
# ---------------------------------------------------------------------------

@dataclass
class AgenticConfig:
    max_tool_calls: int
    max_tool_calls_rerun: int
    num_proposals: int


def load_agentic_config() -> AgenticConfig:
    return AgenticConfig(
        max_tool_calls=int(_optional_env("MAX_TOOL_CALLS", "10")),
        max_tool_calls_rerun=int(_optional_env("MAX_TOOL_CALLS_RERUN", "6")),
        num_proposals=int(_optional_env("NUM_PROPOSALS", "3")),
    )


# ---------------------------------------------------------------------------
# Subreddit and keyword config
# ---------------------------------------------------------------------------

@dataclass
class SubredditEntry:
    name: str
    scan_posts: bool
    scan_comments: bool


@dataclass
class KeywordConfig:
    must_match_any: list[str]
    exclude_if_contains: list[str]


def load_subreddits(scan_config: ScanConfig) -> list[SubredditEntry]:
    path = _optional_env("SUBREDDITS_FILE", "./subreddits.json")
    raw = _load_json_file(path, "SUBREDDITS_FILE")
    if not isinstance(raw, list) or not raw:
        raise ConfigError("subreddits.json must be a non-empty JSON array")
    entries = []
    for item in raw:
        if "name" not in item:
            raise ConfigError(f"subreddits.json entry missing 'name': {item}")
        entries.append(SubredditEntry(
            name=item["name"],
            scan_posts=item.get("scan_posts", scan_config.scan_posts),
            scan_comments=item.get("scan_comments", scan_config.scan_comments),
        ))
    return entries


def load_keywords() -> KeywordConfig:
    path = _optional_env("KEYWORDS_FILE", "./keywords.json")
    raw = _load_json_file(path, "KEYWORDS_FILE")
    if not isinstance(raw, dict):
        raise ConfigError("keywords.json must be a JSON object")
    must = raw.get("must_match_any", [])
    exclude = raw.get("exclude_if_contains", [])
    if not must:
        raise ConfigError("keywords.json 'must_match_any' must be a non-empty list")
    return KeywordConfig(must_match_any=must, exclude_if_contains=exclude)


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

def load_reply_prompt() -> AssembledPrompt:
    base_path = _optional_env("PROMPTS_BASE_FILE", "./prompts_base.json")
    reply_path = _optional_env("PROMPTS_REPLY_FILE", "./prompts_reply.json")

    base = _load_json_file(base_path, "PROMPTS_BASE_FILE")
    reply = _load_json_file(reply_path, "PROMPTS_REPLY_FILE")

    for key in ("system_prompt",):
        if key not in base:
            raise ConfigError(f"prompts_base.json missing required key: {key!r}")
    for key in ("instructions", "output_format"):
        if key not in reply:
            raise ConfigError(f"prompts_reply.json missing required key: {key!r}")

    return AssembledPrompt(
        system=_assemble_system(base),
        instructions=reply["instructions"],
        output_format=reply["output_format"],
        tool_use_guidance=None,
    )


def load_newpost_prompt() -> AssembledPrompt:
    base_path = _optional_env("PROMPTS_BASE_FILE", "./prompts_base.json")
    newpost_path = _optional_env("PROMPTS_NEWPOST_FILE", "./prompts_newpost.json")

    base = _load_json_file(base_path, "PROMPTS_BASE_FILE")
    newpost = _load_json_file(newpost_path, "PROMPTS_NEWPOST_FILE")

    for key in ("system_prompt",):
        if key not in base:
            raise ConfigError(f"prompts_base.json missing required key: {key!r}")
    for key in ("instructions", "output_format", "tool_use_guidance", "proposal_format"):
        if key not in newpost:
            raise ConfigError(f"prompts_newpost.json missing required key: {key!r}")

    return AssembledPrompt(
        system=_assemble_system(base),
        instructions=newpost["instructions"],
        output_format=newpost["output_format"],
        tool_use_guidance=newpost["tool_use_guidance"],
    )
