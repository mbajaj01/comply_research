import json
import logging
from dataclasses import dataclass, field
from uuid import uuid4

from config import AIConfig, AgenticConfig, AssembledPrompt
from scanner import MatchedItem
from tools import ToolRegistry, TOOL_SCHEMAS, TOOL_SCHEMAS_OPENAI

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    text: str | None
    tool_calls: list[dict]   # normalised: [{"id": ..., "name": ..., "inputs": {...}}, ...]


@dataclass
class Proposal:
    title: str
    body: str


@dataclass
class SessionContext:
    id: str = field(default_factory=lambda: uuid4().hex[:8])
    guidance: str = ""
    subreddit: str = ""
    selected_proposal: Proposal | None = None
    refinement: str | None = None
    messages: list = field(default_factory=list)
    tool_call_count: int = 0


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class DraftError(Exception):
    pass


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

class LLMClient:
    def __init__(self, ai_config: AIConfig) -> None:
        self._provider = ai_config.provider
        self._model = ai_config.model

        if ai_config.provider == "openai":
            import openai
            self._openai = openai.OpenAI(api_key=ai_config.openai_api_key)
        else:
            import anthropic
            self._anthropic = anthropic.Anthropic(api_key=ai_config.anthropic_api_key)

    def complete(self, messages: list, system: str, tools: list | None = None) -> LLMResponse:
        try:
            if self._provider == "openai":
                return self._complete_openai(messages, system, tools)
            return self._complete_anthropic(messages, system, tools)
        except Exception as e:
            raise DraftError(f"LLM call failed ({self._provider}/{self._model}): {e}") from e

    def _complete_openai(self, messages: list, system: str, tools: list | None) -> LLMResponse:
        all_messages = [{"role": "system", "content": system}] + messages
        kwargs = {"model": self._model, "messages": all_messages}
        if tools:
            kwargs["tools"] = tools

        response = self._openai.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message

        tool_calls = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "inputs": json.loads(tc.function.arguments),
                })

        return LLMResponse(
            text=msg.content,
            tool_calls=tool_calls,
        )

    def _complete_anthropic(self, messages: list, system: str, tools: list | None) -> LLMResponse:
        kwargs = {
            "model": self._model,
            "max_tokens": 4096,
            "system": system,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools

        response = self._anthropic.messages.create(**kwargs)

        text = None
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text = block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "inputs": block.input,
                })

        return LLMResponse(text=text, tool_calls=tool_calls)


# ---------------------------------------------------------------------------
# Simple draft (reply flow)
# ---------------------------------------------------------------------------

def simple_draft(item: MatchedItem, prompt: AssembledPrompt, llm: LLMClient) -> str:
    user_message = _build_reply_user_message(item, prompt)
    messages = [{"role": "user", "content": user_message}]

    response = llm.complete(messages, system=prompt.system)

    if not response.text:
        raise DraftError(f"LLM returned no text for item {item.id}")

    return response.text.strip()


def _build_reply_user_message(item: MatchedItem, prompt: AssembledPrompt) -> str:
    return (
        f"{prompt.instructions}\n\n"
        f"Reddit {item.type} in r/{item.subreddit}:\n"
        f"Title: {item.title}\n"
        f"Body: {item.body or '(no body)'}\n\n"
        f"Output format: {prompt.output_format}"
    )


# ---------------------------------------------------------------------------
# Agentic draft (new post flow)
# ---------------------------------------------------------------------------

def agentic_draft(
    session: SessionContext,
    prompt: AssembledPrompt,
    tool_registry: ToolRegistry,
    ai_config: AIConfig,
    agentic_config: AgenticConfig,
    llm: LLMClient,
    max_tool_calls: int,
) -> list[Proposal]:
    tools = TOOL_SCHEMAS if ai_config.provider == "anthropic" else TOOL_SCHEMAS_OPENAI

    if not session.messages:
        session.messages = [{"role": "user", "content": _build_newpost_user_message(session, prompt, agentic_config)}]

    while True:
        response = llm.complete(session.messages, system=prompt.system, tools=tools)

        if response.tool_calls:
            session.messages.append(_assistant_message(response, ai_config.provider))
            tool_results = _execute_tool_calls(response.tool_calls, tool_registry, ai_config.provider)
            session.messages.extend(tool_results)
            session.tool_call_count += len(response.tool_calls)
            logger.debug("Tool calls executed: %d total so far", session.tool_call_count)

            if session.tool_call_count >= max_tool_calls:
                logger.warning("Tool call budget exhausted (%d). Forcing final answer.", session.tool_call_count)
                nudge = (
                    "You have reached the tool call limit. "
                    "Based on everything you have gathered so far, produce your final proposals now."
                )
                session.messages.append({"role": "user", "content": nudge})
                final = llm.complete(session.messages, system=prompt.system)
                return _parse_proposals(final.text, session.id)

        elif response.text:
            return _parse_proposals(response.text, session.id)

        else:
            raise DraftError(f"LLM returned neither text nor tool calls in session {session.id}")


def _build_newpost_user_message(
    session: SessionContext,
    prompt: AssembledPrompt,
    agentic_config: AgenticConfig,
) -> str:
    parts = [prompt.instructions]

    if prompt.tool_use_guidance:
        parts.append(f"Tool use guidance: {prompt.tool_use_guidance}")

    parts.append(
        f"User guidance: {session.guidance}\n"
        f"Target subreddit: r/{session.subreddit}"
    )

    if session.selected_proposal and session.refinement:
        parts.append(
            f"Previously selected proposal:\n"
            f"Title: {session.selected_proposal.title}\n"
            f"Body: {session.selected_proposal.body}\n\n"
            f"User refinement request: {session.refinement}"
        )

    parts.append(
        f"Output format: {prompt.output_format}\n"
        f"Generate exactly {agentic_config.num_proposals} proposals as a JSON array: "
        f'[{{"title": "...", "body": "..."}}, ...]'
        f"\nRespond with only the JSON array — no preamble, no trailing text."
    )

    return "\n\n".join(parts)


def _parse_proposals(text: str | None, session_id: str) -> list[Proposal]:
    if not text:
        raise DraftError(f"LLM returned no text when proposals were expected (session {session_id})")

    stripped = text.strip()
    # Strip markdown code fences if the model wrapped the JSON
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as e:
        raise DraftError(
            f"Failed to parse proposals as JSON (session {session_id}): {e}\nRaw text: {text[:300]}"
        ) from e

    if not isinstance(data, list) or not data:
        raise DraftError(f"Proposals JSON must be a non-empty array (session {session_id})")

    proposals = []
    for i, item in enumerate(data):
        if "title" not in item or "body" not in item:
            raise DraftError(f"Proposal {i} missing 'title' or 'body' (session {session_id})")
        proposals.append(Proposal(title=item["title"], body=item["body"]))

    return proposals


def _assistant_message(response: LLMResponse, provider: str) -> dict:
    if provider == "anthropic":
        content = []
        if response.text:
            content.append({"type": "text", "text": response.text})
        for tc in response.tool_calls:
            content.append({
                "type": "tool_use",
                "id": tc["id"],
                "name": tc["name"],
                "input": tc["inputs"],
            })
        return {"role": "assistant", "content": content}
    else:
        tool_calls = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["name"], "arguments": json.dumps(tc["inputs"])},
            }
            for tc in response.tool_calls
        ]
        return {"role": "assistant", "content": response.text, "tool_calls": tool_calls}


def _execute_tool_calls(tool_calls: list[dict], registry: ToolRegistry, provider: str) -> list[dict]:
    if provider == "anthropic":
        results = []
        for tc in tool_calls:
            result = registry.execute(tc["name"], tc["inputs"])
            results.append({
                "type": "tool_result",
                "tool_use_id": tc["id"],
                "content": result,
            })
        return [{"role": "user", "content": results}]
    else:
        messages = []
        for tc in tool_calls:
            result = registry.execute(tc["name"], tc["inputs"])
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result,
            })
        return messages
