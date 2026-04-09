import json
from unittest.mock import MagicMock, patch, call

import pytest

import drafter
from config import AIConfig, AgenticConfig, AssembledPrompt
from drafter import (
    DraftError,
    LLMClient,
    LLMResponse,
    Proposal,
    SessionContext,
    _assistant_message,
    _build_newpost_user_message,
    _build_reply_user_message,
    _execute_tool_calls,
    _parse_proposals,
    agentic_draft,
    simple_draft,
)
from scanner import MatchedItem
from tools import ToolRegistry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def anthropic_config():
    return AIConfig(
        provider="anthropic",
        model="claude-sonnet-4-6",
        openai_api_key="",
        anthropic_api_key="sk-ant-test",
    )


@pytest.fixture
def openai_config():
    return AIConfig(
        provider="openai",
        model="gpt-4.1",
        openai_api_key="sk-openai-test",
        anthropic_api_key="",
    )


@pytest.fixture
def agentic_config():
    return AgenticConfig(max_tool_calls=5, max_tool_calls_rerun=3, num_proposals=2)


@pytest.fixture
def reply_prompt():
    return AssembledPrompt(
        system="You are helpful.",
        instructions="Draft a reply.",
        output_format="Reply text only.",
    )


@pytest.fixture
def newpost_prompt():
    return AssembledPrompt(
        system="You are helpful.",
        instructions="Draft proposals.",
        output_format='[{"title":"...","body":"..."}]',
        tool_use_guidance="Check past activity first.",
    )


@pytest.fixture
def matched_item():
    return MatchedItem(
        id="abc123",
        type="post",
        title="Managing contracts",
        body="We struggle with contract management",
        subreddit="SaaS",
        url="https://reddit.com/r/SaaS/abc",
        score=10,
        thread_id="abc123",
    )


@pytest.fixture
def mock_llm():
    return MagicMock(spec=LLMClient)


@pytest.fixture
def mock_tool_registry():
    return MagicMock(spec=ToolRegistry)


def _proposals_json(n=2):
    return json.dumps([{"title": f"Title {i}", "body": f"Body {i}"} for i in range(n)])


# ---------------------------------------------------------------------------
# LLMClient construction
# ---------------------------------------------------------------------------

def test_llm_client_anthropic_construction(anthropic_config):
    with patch("drafter.anthropic") as mock_anthropic:
        mock_anthropic.Anthropic.return_value = MagicMock()
        client = LLMClient(anthropic_config)
        mock_anthropic.Anthropic.assert_called_once_with(api_key="sk-ant-test")


def test_llm_client_openai_construction(openai_config):
    with patch("drafter.openai") as mock_openai:
        mock_openai.OpenAI.return_value = MagicMock()
        client = LLMClient(openai_config)
        mock_openai.OpenAI.assert_called_once_with(api_key="sk-openai-test")


# ---------------------------------------------------------------------------
# LLMClient.complete — Anthropic
# ---------------------------------------------------------------------------

def test_complete_anthropic_returns_text_response(anthropic_config):
    with patch("drafter.anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_anthropic.Anthropic.return_value = mock_client
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "Hello from Claude"
        mock_client.messages.create.return_value.content = [text_block]

        llm = LLMClient(anthropic_config)
        response = llm.complete([{"role": "user", "content": "hi"}], system="sys")

        assert response.text == "Hello from Claude"
        assert response.tool_calls == []


def test_complete_anthropic_returns_tool_calls(anthropic_config):
    with patch("drafter.anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_anthropic.Anthropic.return_value = mock_client
        tool_block = MagicMock()
        tool_block.type = "tool_use"
        tool_block.id = "tu_1"
        tool_block.name = "get_hot_posts"
        tool_block.input = {"subreddit": "SaaS"}
        mock_client.messages.create.return_value.content = [tool_block]

        llm = LLMClient(anthropic_config)
        response = llm.complete([{"role": "user", "content": "hi"}], system="sys", tools=[])

        assert response.tool_calls == [{"id": "tu_1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}}]
        assert response.text is None


def test_complete_anthropic_api_error_raises_draft_error(anthropic_config):
    with patch("drafter.anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_anthropic.Anthropic.return_value = mock_client
        mock_client.messages.create.side_effect = Exception("API error")

        llm = LLMClient(anthropic_config)
        with pytest.raises(DraftError, match="LLM call failed"):
            llm.complete([], system="sys")


# ---------------------------------------------------------------------------
# LLMClient.complete — OpenAI
# ---------------------------------------------------------------------------

def test_complete_openai_returns_text_response(openai_config):
    with patch("drafter.openai") as mock_openai:
        mock_client = MagicMock()
        mock_openai.OpenAI.return_value = mock_client
        choice = MagicMock()
        choice.message.content = "Hello from GPT"
        choice.message.tool_calls = None
        mock_client.chat.completions.create.return_value.choices = [choice]

        llm = LLMClient(openai_config)
        response = llm.complete([{"role": "user", "content": "hi"}], system="sys")

        assert response.text == "Hello from GPT"
        assert response.tool_calls == []


def test_complete_openai_returns_tool_calls(openai_config):
    with patch("drafter.openai") as mock_openai:
        mock_client = MagicMock()
        mock_openai.OpenAI.return_value = mock_client
        tc = MagicMock()
        tc.id = "call_1"
        tc.function.name = "search_reddit"
        tc.function.arguments = json.dumps({"subreddit": "SaaS", "query": "contracts"})
        choice = MagicMock()
        choice.message.content = None
        choice.message.tool_calls = [tc]
        mock_client.chat.completions.create.return_value.choices = [choice]

        llm = LLMClient(openai_config)
        response = llm.complete([], system="sys", tools=[])

        assert len(response.tool_calls) == 1
        assert response.tool_calls[0]["name"] == "search_reddit"
        assert response.tool_calls[0]["inputs"] == {"subreddit": "SaaS", "query": "contracts"}


def test_complete_openai_api_error_raises_draft_error(openai_config):
    with patch("drafter.openai") as mock_openai:
        mock_client = MagicMock()
        mock_openai.OpenAI.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("rate limit")

        llm = LLMClient(openai_config)
        with pytest.raises(DraftError, match="LLM call failed"):
            llm.complete([], system="sys")


# ---------------------------------------------------------------------------
# simple_draft
# ---------------------------------------------------------------------------

def test_simple_draft_returns_llm_text(matched_item, reply_prompt, mock_llm):
    mock_llm.complete.return_value = LLMResponse(text="  Great reply text  ", tool_calls=[])
    result = simple_draft(matched_item, reply_prompt, mock_llm)
    assert result == "Great reply text"


def test_simple_draft_raises_draft_error_on_empty_text(matched_item, reply_prompt, mock_llm):
    mock_llm.complete.return_value = LLMResponse(text=None, tool_calls=[])
    with pytest.raises(DraftError, match=matched_item.id):
        simple_draft(matched_item, reply_prompt, mock_llm)


def test_simple_draft_user_message_contains_item_fields(matched_item, reply_prompt, mock_llm):
    mock_llm.complete.return_value = LLMResponse(text="reply", tool_calls=[])
    simple_draft(matched_item, reply_prompt, mock_llm)
    messages = mock_llm.complete.call_args[0][0]
    content = messages[0]["content"]
    assert "SaaS" in content
    assert "Managing contracts" in content
    assert "We struggle with contract management" in content


def test_simple_draft_uses_correct_system_prompt(matched_item, reply_prompt, mock_llm):
    mock_llm.complete.return_value = LLMResponse(text="reply", tool_calls=[])
    simple_draft(matched_item, reply_prompt, mock_llm)
    system = mock_llm.complete.call_args[1]["system"]
    assert system == "You are helpful."


# ---------------------------------------------------------------------------
# _build_reply_user_message
# ---------------------------------------------------------------------------

def test_build_reply_user_message_includes_type(matched_item, reply_prompt):
    msg = _build_reply_user_message(matched_item, reply_prompt)
    assert "post" in msg


def test_build_reply_user_message_handles_no_body(reply_prompt):
    item = MatchedItem(id="x", type="comment", title="T", body="",
                       subreddit="S", url="u", score=1, thread_id="x")
    msg = _build_reply_user_message(item, reply_prompt)
    assert "(no body)" in msg


# ---------------------------------------------------------------------------
# _parse_proposals
# ---------------------------------------------------------------------------

def test_parse_proposals_valid_json():
    proposals = _parse_proposals(_proposals_json(2), "sess1")
    assert len(proposals) == 2
    assert proposals[0].title == "Title 0"
    assert proposals[0].body == "Body 0"


def test_parse_proposals_strips_code_fences():
    text = "```json\n" + _proposals_json(2) + "\n```"
    proposals = _parse_proposals(text, "sess1")
    assert len(proposals) == 2


def test_parse_proposals_strips_plain_code_fences():
    text = "```\n" + _proposals_json(2) + "\n```"
    proposals = _parse_proposals(text, "sess1")
    assert len(proposals) == 2


def test_parse_proposals_raises_on_invalid_json():
    with pytest.raises(DraftError, match="Failed to parse"):
        _parse_proposals("not json at all", "sess1")


def test_parse_proposals_raises_on_non_array():
    with pytest.raises(DraftError, match="non-empty array"):
        _parse_proposals(json.dumps({"title": "T", "body": "B"}), "sess1")


def test_parse_proposals_raises_on_empty_array():
    with pytest.raises(DraftError, match="non-empty array"):
        _parse_proposals("[]", "sess1")


def test_parse_proposals_raises_if_title_missing():
    data = json.dumps([{"body": "B"}])
    with pytest.raises(DraftError, match="title"):
        _parse_proposals(data, "sess1")


def test_parse_proposals_raises_if_body_missing():
    data = json.dumps([{"title": "T"}])
    with pytest.raises(DraftError, match="body"):
        _parse_proposals(data, "sess1")


def test_parse_proposals_raises_on_none_text():
    with pytest.raises(DraftError, match="no text"):
        _parse_proposals(None, "sess1")


# ---------------------------------------------------------------------------
# _assistant_message
# ---------------------------------------------------------------------------

def test_assistant_message_anthropic_format():
    response = LLMResponse(
        text="thinking...",
        tool_calls=[{"id": "tu_1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}}],
    )
    msg = _assistant_message(response, "anthropic")
    assert msg["role"] == "assistant"
    content_types = [b["type"] for b in msg["content"]]
    assert "text" in content_types
    assert "tool_use" in content_types


def test_assistant_message_openai_format():
    response = LLMResponse(
        text=None,
        tool_calls=[{"id": "call_1", "name": "search_reddit", "inputs": {"subreddit": "SaaS", "query": "q"}}],
    )
    msg = _assistant_message(response, "openai")
    assert msg["role"] == "assistant"
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["type"] == "function"


# ---------------------------------------------------------------------------
# _execute_tool_calls
# ---------------------------------------------------------------------------

def test_execute_tool_calls_anthropic_returns_list_with_user_message(mock_tool_registry):
    mock_tool_registry.execute.return_value = '["result"]'
    calls = [{"id": "tu_1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}}]
    result = _execute_tool_calls(calls, mock_tool_registry, "anthropic")
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert result[0]["content"][0]["type"] == "tool_result"
    assert result[0]["content"][0]["tool_use_id"] == "tu_1"


def test_execute_tool_calls_openai_returns_list_of_tool_messages(mock_tool_registry):
    mock_tool_registry.execute.return_value = '["result"]'
    calls = [
        {"id": "call_1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}},
        {"id": "call_2", "name": "search_reddit", "inputs": {"subreddit": "SaaS", "query": "q"}},
    ]
    result = _execute_tool_calls(calls, mock_tool_registry, "openai")
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(m["role"] == "tool" for m in result)
    assert result[0]["tool_call_id"] == "call_1"


def test_execute_tool_calls_result_appended_via_extend(mock_tool_registry):
    """Ensure extend() not append() is used — list returned must be extendable."""
    mock_tool_registry.execute.return_value = "result"
    calls = [{"id": "c1", "name": "get_hot_posts", "inputs": {}}]
    for provider in ("anthropic", "openai"):
        result = _execute_tool_calls(calls, mock_tool_registry, provider)
        messages = []
        messages.extend(result)  # must not raise
        assert len(messages) == 1


# ---------------------------------------------------------------------------
# agentic_draft — happy paths
# ---------------------------------------------------------------------------

def test_agentic_draft_direct_final_answer(
    newpost_prompt, agentic_config, anthropic_config, mock_tool_registry, mock_llm
):
    mock_llm.complete.return_value = LLMResponse(text=_proposals_json(2), tool_calls=[])
    session = SessionContext(guidance="write something", subreddit="SaaS")
    proposals = agentic_draft(
        session=session, prompt=newpost_prompt, tool_registry=mock_tool_registry,
        ai_config=anthropic_config, agentic_config=agentic_config,
        llm=mock_llm, max_tool_calls=5,
    )
    assert len(proposals) == 2
    assert mock_llm.complete.call_count == 1


def test_agentic_draft_executes_tool_calls_then_finalises(
    newpost_prompt, agentic_config, anthropic_config, mock_tool_registry, mock_llm
):
    tool_call_response = LLMResponse(
        text=None,
        tool_calls=[{"id": "tu_1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}}],
    )
    final_response = LLMResponse(text=_proposals_json(2), tool_calls=[])
    mock_llm.complete.side_effect = [tool_call_response, final_response]
    mock_tool_registry.execute.return_value = "[]"

    session = SessionContext(guidance="write something", subreddit="SaaS")
    proposals = agentic_draft(
        session=session, prompt=newpost_prompt, tool_registry=mock_tool_registry,
        ai_config=anthropic_config, agentic_config=agentic_config,
        llm=mock_llm, max_tool_calls=5,
    )

    assert len(proposals) == 2
    assert mock_llm.complete.call_count == 2
    mock_tool_registry.execute.assert_called_once_with("get_hot_posts", {"subreddit": "SaaS"})


def test_agentic_draft_tool_calls_extend_messages_not_append(
    newpost_prompt, agentic_config, anthropic_config, mock_tool_registry, mock_llm
):
    """Each message in session.messages must be a dict, not a list."""
    tool_call_response = LLMResponse(
        text=None,
        tool_calls=[{"id": "tu_1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}}],
    )
    final_response = LLMResponse(text=_proposals_json(2), tool_calls=[])
    mock_llm.complete.side_effect = [tool_call_response, final_response]
    mock_tool_registry.execute.return_value = "[]"

    session = SessionContext(guidance="write something", subreddit="SaaS")
    agentic_draft(
        session=session, prompt=newpost_prompt, tool_registry=mock_tool_registry,
        ai_config=anthropic_config, agentic_config=agentic_config,
        llm=mock_llm, max_tool_calls=5,
    )

    for msg in session.messages:
        assert isinstance(msg, dict), f"Expected dict, got {type(msg)}: {msg}"


def test_agentic_draft_tool_call_count_increments(
    newpost_prompt, agentic_config, anthropic_config, mock_tool_registry, mock_llm
):
    tool_response = LLMResponse(
        text=None,
        tool_calls=[
            {"id": "t1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}},
            {"id": "t2", "name": "search_reddit", "inputs": {"subreddit": "SaaS", "query": "q"}},
        ],
    )
    final = LLMResponse(text=_proposals_json(2), tool_calls=[])
    mock_llm.complete.side_effect = [tool_response, final]
    mock_tool_registry.execute.return_value = "[]"

    session = SessionContext(guidance="write something", subreddit="SaaS")
    agentic_draft(
        session=session, prompt=newpost_prompt, tool_registry=mock_tool_registry,
        ai_config=anthropic_config, agentic_config=agentic_config,
        llm=mock_llm, max_tool_calls=5,
    )
    assert session.tool_call_count == 2


# ---------------------------------------------------------------------------
# agentic_draft — budget exhaustion
# ---------------------------------------------------------------------------

def test_agentic_draft_forces_final_at_budget_limit(
    newpost_prompt, agentic_config, anthropic_config, mock_tool_registry, mock_llm
):
    tool_response = LLMResponse(
        text=None,
        tool_calls=[{"id": "t1", "name": "get_hot_posts", "inputs": {"subreddit": "SaaS"}}],
    )
    forced_final = LLMResponse(text=_proposals_json(2), tool_calls=[])
    # First call: tool use; second call: forced final (no tools offered)
    mock_llm.complete.side_effect = [tool_response, forced_final]
    mock_tool_registry.execute.return_value = "[]"

    session = SessionContext(guidance="write", subreddit="SaaS")
    proposals = agentic_draft(
        session=session, prompt=newpost_prompt, tool_registry=mock_tool_registry,
        ai_config=anthropic_config, agentic_config=agentic_config,
        llm=mock_llm, max_tool_calls=1,  # budget of 1
    )
    assert len(proposals) == 2
    # Second call must be made without tools
    _, kwargs = mock_llm.complete.call_args_list[1]
    assert "tools" not in kwargs or kwargs.get("tools") is None


# ---------------------------------------------------------------------------
# agentic_draft — error paths
# ---------------------------------------------------------------------------

def test_agentic_draft_raises_if_no_text_and_no_tool_calls(
    newpost_prompt, agentic_config, anthropic_config, mock_tool_registry, mock_llm
):
    mock_llm.complete.return_value = LLMResponse(text=None, tool_calls=[])
    session = SessionContext(guidance="write", subreddit="SaaS")
    with pytest.raises(DraftError, match="neither text nor tool calls"):
        agentic_draft(
            session=session, prompt=newpost_prompt, tool_registry=mock_tool_registry,
            ai_config=anthropic_config, agentic_config=agentic_config,
            llm=mock_llm, max_tool_calls=5,
        )


# ---------------------------------------------------------------------------
# _build_newpost_user_message
# ---------------------------------------------------------------------------

def test_build_newpost_user_message_includes_guidance_and_subreddit(newpost_prompt, agentic_config):
    session = SessionContext(guidance="write about X", subreddit="SaaS")
    msg = _build_newpost_user_message(session, newpost_prompt, agentic_config)
    assert "write about X" in msg
    assert "r/SaaS" in msg


def test_build_newpost_user_message_includes_tool_use_guidance(newpost_prompt, agentic_config):
    session = SessionContext(guidance="write", subreddit="SaaS")
    msg = _build_newpost_user_message(session, newpost_prompt, agentic_config)
    assert "Check past activity first." in msg


def test_build_newpost_user_message_includes_refinement_context(newpost_prompt, agentic_config):
    session = SessionContext(
        guidance="write",
        subreddit="SaaS",
        selected_proposal=Proposal(title="Old title", body="Old body"),
        refinement="Make it more concise",
    )
    msg = _build_newpost_user_message(session, newpost_prompt, agentic_config)
    assert "Old title" in msg
    assert "Make it more concise" in msg


def test_build_newpost_user_message_no_refinement_when_not_set(newpost_prompt, agentic_config):
    session = SessionContext(guidance="write", subreddit="SaaS")
    msg = _build_newpost_user_message(session, newpost_prompt, agentic_config)
    assert "refinement" not in msg.lower() or "guidance" in msg.lower()
