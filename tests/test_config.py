import json
import os
import pytest

import config
from config import ConfigError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    """Remove all agent-related env vars before each test."""
    keys = [
        "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USERNAME", "REDDIT_PASSWORD",
        "AI_PROVIDER", "AI_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
        "TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID",
        "POLL_INTERVAL", "POST_LIMIT", "COMMENT_LIMIT", "MIN_POST_SCORE",
        "SCAN_POSTS", "SCAN_COMMENTS", "MIN_POST_GAP_SECONDS", "MAX_DAILY_POSTS",
        "MAX_TOOL_CALLS", "MAX_TOOL_CALLS_RERUN", "NUM_PROPOSALS",
        "SUBREDDITS_FILE", "KEYWORDS_FILE",
        "PROMPTS_BASE_FILE", "PROMPTS_REPLY_FILE", "PROMPTS_NEWPOST_FILE",
    ]
    for k in keys:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def reddit_env(monkeypatch):
    monkeypatch.setenv("REDDIT_CLIENT_ID", "cid")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "csecret")
    monkeypatch.setenv("REDDIT_USERNAME", "user")
    monkeypatch.setenv("REDDIT_PASSWORD", "pass")


@pytest.fixture
def anthropic_env(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "anthropic")
    monkeypatch.setenv("AI_MODEL", "claude-sonnet-4-6")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")


@pytest.fixture
def openai_env(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.setenv("AI_MODEL", "gpt-4.1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")


@pytest.fixture
def telegram_env(monkeypatch):
    monkeypatch.setenv("TELEGRAM_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "456")


@pytest.fixture
def base_prompt_file(tmp_path):
    data = {
        "system_prompt": "You are helpful.",
        "tone_rules": ["Be concise", "Be direct"],
        "never_do": ["Spam", "Lie"],
    }
    p = tmp_path / "prompts_base.json"
    p.write_text(json.dumps(data))
    return str(p)


@pytest.fixture
def reply_prompt_file(tmp_path):
    data = {"instructions": "Reply helpfully.", "output_format": "Reply text only."}
    p = tmp_path / "prompts_reply.json"
    p.write_text(json.dumps(data))
    return str(p)


@pytest.fixture
def newpost_prompt_file(tmp_path):
    data = {
        "instructions": "Draft a post.",
        "tool_use_guidance": "Check past activity first.",
        "proposal_format": "JSON array.",
        "output_format": '[{"title": "...", "body": "..."}]',
    }
    p = tmp_path / "prompts_newpost.json"
    p.write_text(json.dumps(data))
    return str(p)


# ---------------------------------------------------------------------------
# Reddit config
# ---------------------------------------------------------------------------

def test_load_reddit_config_happy_path(reddit_env):
    cfg = config.load_reddit_config()
    assert cfg.client_id == "cid"
    assert cfg.client_secret == "csecret"
    assert cfg.username == "user"
    assert cfg.password == "pass"


@pytest.mark.parametrize("missing_key", [
    "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USERNAME", "REDDIT_PASSWORD"
])
def test_load_reddit_config_missing_field_raises(reddit_env, monkeypatch, missing_key):
    monkeypatch.delenv(missing_key)
    with pytest.raises(ConfigError, match=missing_key):
        config.load_reddit_config()


# ---------------------------------------------------------------------------
# AI config
# ---------------------------------------------------------------------------

def test_load_ai_config_anthropic(anthropic_env):
    cfg = config.load_ai_config()
    assert cfg.provider == "anthropic"
    assert cfg.model == "claude-sonnet-4-6"
    assert cfg.anthropic_api_key == "sk-ant-test"


def test_load_ai_config_openai(openai_env):
    cfg = config.load_ai_config()
    assert cfg.provider == "openai"
    assert cfg.model == "gpt-4.1"
    assert cfg.openai_api_key == "sk-openai-test"


def test_load_ai_config_invalid_provider_raises(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("AI_MODEL", "some-model")
    with pytest.raises(ConfigError, match="AI_PROVIDER"):
        config.load_ai_config()


def test_load_ai_config_missing_model_raises(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    with pytest.raises(ConfigError, match="AI_MODEL"):
        config.load_ai_config()


def test_load_ai_config_anthropic_missing_key_raises(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "anthropic")
    monkeypatch.setenv("AI_MODEL", "claude-sonnet-4-6")
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        config.load_ai_config()


def test_load_ai_config_openai_missing_key_raises(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.setenv("AI_MODEL", "gpt-4.1")
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        config.load_ai_config()


# ---------------------------------------------------------------------------
# Telegram config
# ---------------------------------------------------------------------------

def test_load_telegram_config_happy_path(telegram_env):
    cfg = config.load_telegram_config()
    assert cfg.token == "123:ABC"
    assert cfg.chat_id == "456"


@pytest.mark.parametrize("missing_key", ["TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID"])
def test_load_telegram_config_missing_field_raises(telegram_env, monkeypatch, missing_key):
    monkeypatch.delenv(missing_key)
    with pytest.raises(ConfigError, match=missing_key):
        config.load_telegram_config()


# ---------------------------------------------------------------------------
# Scan config
# ---------------------------------------------------------------------------

def test_load_scan_config_defaults():
    cfg = config.load_scan_config()
    assert cfg.poll_interval == 300
    assert cfg.post_limit == 25
    assert cfg.comment_limit == 50
    assert cfg.min_post_score == 0
    assert cfg.scan_posts is True
    assert cfg.scan_comments is True


def test_load_scan_config_custom_values(monkeypatch):
    monkeypatch.setenv("POLL_INTERVAL", "60")
    monkeypatch.setenv("SCAN_POSTS", "false")
    monkeypatch.setenv("SCAN_COMMENTS", "false")
    cfg = config.load_scan_config()
    assert cfg.poll_interval == 60
    assert cfg.scan_posts is False
    assert cfg.scan_comments is False


# ---------------------------------------------------------------------------
# Safety config
# ---------------------------------------------------------------------------

def test_load_safety_config_defaults():
    cfg = config.load_safety_config()
    assert cfg.min_post_gap_seconds == 600
    assert cfg.max_daily_posts == 20


def test_load_safety_config_custom(monkeypatch):
    monkeypatch.setenv("MIN_POST_GAP_SECONDS", "120")
    monkeypatch.setenv("MAX_DAILY_POSTS", "5")
    cfg = config.load_safety_config()
    assert cfg.min_post_gap_seconds == 120
    assert cfg.max_daily_posts == 5


# ---------------------------------------------------------------------------
# Agentic config
# ---------------------------------------------------------------------------

def test_load_agentic_config_defaults():
    cfg = config.load_agentic_config()
    assert cfg.max_tool_calls == 10
    assert cfg.max_tool_calls_rerun == 6
    assert cfg.num_proposals == 3


def test_load_agentic_config_custom(monkeypatch):
    monkeypatch.setenv("MAX_TOOL_CALLS", "5")
    monkeypatch.setenv("NUM_PROPOSALS", "2")
    cfg = config.load_agentic_config()
    assert cfg.max_tool_calls == 5
    assert cfg.num_proposals == 2


# ---------------------------------------------------------------------------
# Subreddits
# ---------------------------------------------------------------------------

def test_load_subreddits_happy_path(tmp_path, monkeypatch):
    data = [
        {"name": "SaaS", "scan_posts": True, "scan_comments": False},
        {"name": "startups"},
    ]
    f = tmp_path / "subs.json"
    f.write_text(json.dumps(data))
    monkeypatch.setenv("SUBREDDITS_FILE", str(f))
    scan_cfg = config.load_scan_config()
    subs = config.load_subreddits(scan_cfg)
    assert len(subs) == 2
    assert subs[0].name == "SaaS"
    assert subs[0].scan_posts is True
    assert subs[0].scan_comments is False
    # second entry inherits global defaults
    assert subs[1].scan_posts == scan_cfg.scan_posts
    assert subs[1].scan_comments == scan_cfg.scan_comments


def test_load_subreddits_empty_list_raises(tmp_path, monkeypatch):
    f = tmp_path / "subs.json"
    f.write_text("[]")
    monkeypatch.setenv("SUBREDDITS_FILE", str(f))
    with pytest.raises(ConfigError, match="non-empty"):
        config.load_subreddits(config.load_scan_config())


def test_load_subreddits_missing_name_raises(tmp_path, monkeypatch):
    f = tmp_path / "subs.json"
    f.write_text(json.dumps([{"scan_posts": True}]))
    monkeypatch.setenv("SUBREDDITS_FILE", str(f))
    with pytest.raises(ConfigError, match="name"):
        config.load_subreddits(config.load_scan_config())


def test_load_subreddits_file_not_found_raises(monkeypatch):
    monkeypatch.setenv("SUBREDDITS_FILE", "/nonexistent/path.json")
    with pytest.raises(ConfigError, match="not found"):
        config.load_subreddits(config.load_scan_config())


def test_load_subreddits_invalid_json_raises(tmp_path, monkeypatch):
    f = tmp_path / "subs.json"
    f.write_text("not json {")
    monkeypatch.setenv("SUBREDDITS_FILE", str(f))
    with pytest.raises(ConfigError, match="not valid JSON"):
        config.load_subreddits(config.load_scan_config())


# ---------------------------------------------------------------------------
# Keywords
# ---------------------------------------------------------------------------

def test_load_keywords_happy_path(tmp_path, monkeypatch):
    data = {"must_match_any": ["foo", "bar"], "exclude_if_contains": ["spam"]}
    f = tmp_path / "kw.json"
    f.write_text(json.dumps(data))
    monkeypatch.setenv("KEYWORDS_FILE", str(f))
    kw = config.load_keywords()
    assert kw.must_match_any == ["foo", "bar"]
    assert kw.exclude_if_contains == ["spam"]


def test_load_keywords_empty_must_match_raises(tmp_path, monkeypatch):
    f = tmp_path / "kw.json"
    f.write_text(json.dumps({"must_match_any": [], "exclude_if_contains": []}))
    monkeypatch.setenv("KEYWORDS_FILE", str(f))
    with pytest.raises(ConfigError, match="must_match_any"):
        config.load_keywords()


def test_load_keywords_missing_must_match_raises(tmp_path, monkeypatch):
    f = tmp_path / "kw.json"
    f.write_text(json.dumps({"exclude_if_contains": []}))
    monkeypatch.setenv("KEYWORDS_FILE", str(f))
    with pytest.raises(ConfigError, match="must_match_any"):
        config.load_keywords()


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

def test_load_reply_prompt_assembles_correctly(
    monkeypatch, base_prompt_file, reply_prompt_file
):
    monkeypatch.setenv("PROMPTS_BASE_FILE", base_prompt_file)
    monkeypatch.setenv("PROMPTS_REPLY_FILE", reply_prompt_file)
    prompt = config.load_reply_prompt()
    assert "You are helpful." in prompt.system
    assert "Be concise" in prompt.system
    assert "Spam" in prompt.system
    assert prompt.instructions == "Reply helpfully."
    assert prompt.output_format == "Reply text only."
    assert prompt.tool_use_guidance is None


def test_load_newpost_prompt_assembles_correctly(
    monkeypatch, base_prompt_file, newpost_prompt_file
):
    monkeypatch.setenv("PROMPTS_BASE_FILE", base_prompt_file)
    monkeypatch.setenv("PROMPTS_NEWPOST_FILE", newpost_prompt_file)
    prompt = config.load_newpost_prompt()
    assert "You are helpful." in prompt.system
    assert prompt.instructions == "Draft a post."
    assert prompt.tool_use_guidance == "Check past activity first."


def test_load_reply_prompt_missing_key_raises(tmp_path, monkeypatch, base_prompt_file):
    bad = tmp_path / "bad_reply.json"
    bad.write_text(json.dumps({"instructions": "ok"}))  # missing output_format
    monkeypatch.setenv("PROMPTS_BASE_FILE", base_prompt_file)
    monkeypatch.setenv("PROMPTS_REPLY_FILE", str(bad))
    with pytest.raises(ConfigError, match="output_format"):
        config.load_reply_prompt()


def test_load_newpost_prompt_missing_key_raises(tmp_path, monkeypatch, base_prompt_file):
    bad = tmp_path / "bad_newpost.json"
    bad.write_text(json.dumps({"instructions": "ok", "output_format": "x"}))  # missing tool_use_guidance + proposal_format
    monkeypatch.setenv("PROMPTS_BASE_FILE", base_prompt_file)
    monkeypatch.setenv("PROMPTS_NEWPOST_FILE", str(bad))
    with pytest.raises(ConfigError):
        config.load_newpost_prompt()


def test_assemble_system_no_optional_fields(tmp_path, monkeypatch, reply_prompt_file):
    base = tmp_path / "base_minimal.json"
    base.write_text(json.dumps({"system_prompt": "Minimal prompt."}))
    monkeypatch.setenv("PROMPTS_BASE_FILE", str(base))
    monkeypatch.setenv("PROMPTS_REPLY_FILE", reply_prompt_file)
    prompt = config.load_reply_prompt()
    assert prompt.system == "Minimal prompt."
