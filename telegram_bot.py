import logging
import queue
import time
from dataclasses import dataclass, field
from typing import Literal

import requests

from config import TelegramConfig
from drafter import Proposal, SessionContext
from scanner import MatchedItem

logger = logging.getLogger(__name__)

_API_TIMEOUT = 10  # seconds for non-polling requests
_POLL_TIMEOUT = 5  # seconds for getUpdates long-poll


# ---------------------------------------------------------------------------
# Task types placed on send_queue by the Worker
# ---------------------------------------------------------------------------

@dataclass
class SendDraftTask:
    item: MatchedItem
    draft: str


@dataclass
class SendProposalsTask:
    session: SessionContext
    proposals: list[Proposal]


@dataclass
class SendMessageTask:
    text: str


@dataclass
class SendConfirmTask:
    text: str


# ---------------------------------------------------------------------------
# Pending state types (owned by Telegram thread)
# ---------------------------------------------------------------------------

@dataclass
class PendingReply:
    item: MatchedItem
    draft: str
    edited_text: str | None = None


@dataclass
class AwaitingInputContext:
    kind: Literal["edit_reply", "refinement"]
    ref_id: str   # reddit_id for edit_reply; session_id for refinement


# ---------------------------------------------------------------------------
# AgentStatus (shared, lock-protected — defined in agent.py, passed in)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Telegram bot thread
# ---------------------------------------------------------------------------

class TelegramBot:
    def __init__(
        self,
        tg_config: TelegramConfig,
        task_queue: queue.Queue,
        send_queue: queue.Queue,
        agent_status,        # AgentStatus instance from agent.py
        whitelisted_subreddits: list[str],
    ) -> None:
        self._token = tg_config.token
        self._chat_id = tg_config.chat_id
        self._task_queue = task_queue
        self._send_queue = send_queue
        self._status = agent_status
        self._whitelisted = whitelisted_subreddits
        self._base_url = f"https://api.telegram.org/bot{self._token}"

        # State owned exclusively by this thread
        self._pending: dict[str, PendingReply] = {}         # reddit_id → PendingReply
        self._pending_sessions: dict[str, SessionContext] = {}  # session_id → SessionContext
        self._proposals_map: dict[str, list[Proposal]] = {}     # session_id → proposals list
        self._awaiting_input: dict[str, AwaitingInputContext] = {}  # chat_id → context
        self._offset: int = 0
        self._last_status: str = ""

    def run(self) -> None:
        logger.info("Telegram thread started")
        while True:
            try:
                self._tick()
            except Exception as e:
                logger.error("Telegram thread error: %s", e, exc_info=True)
                time.sleep(2)

    def _tick(self) -> None:
        updates = self._get_updates()
        for update in updates:
            self._process_update(update)

        self._drain_send_queue()
        self._maybe_send_status_update()

    # ---------------------------------------------------------------------------
    # Telegram API helpers
    # ---------------------------------------------------------------------------

    def _get_updates(self) -> list[dict]:
        try:
            resp = requests.get(
                f"{self._base_url}/getUpdates",
                params={"offset": self._offset, "timeout": _POLL_TIMEOUT},
                timeout=_POLL_TIMEOUT + 5,
            )
            data = resp.json()
            if not data.get("ok"):
                logger.warning("getUpdates returned not-ok: %s", data)
                return []
            updates = data.get("result", [])
            if updates:
                self._offset = updates[-1]["update_id"] + 1
            return updates
        except requests.RequestException as e:
            logger.warning("getUpdates failed: %s", e)
            return []

    def _send(self, text: str, reply_markup: dict | None = None) -> dict | None:
        payload = {
            "chat_id": self._chat_id,
            "text": text,
            "parse_mode": "HTML",
        }
        if reply_markup:
            payload["reply_markup"] = reply_markup
        try:
            resp = requests.post(
                f"{self._base_url}/sendMessage",
                json=payload,
                timeout=_API_TIMEOUT,
            )
            data = resp.json()
            if not data.get("ok"):
                logger.warning("sendMessage failed: %s", data)
                return None
            return data.get("result")
        except requests.RequestException as e:
            logger.warning("sendMessage error: %s", e)
            return None

    def _edit_message(self, message_id: int, text: str, reply_markup: dict | None = None) -> None:
        payload = {
            "chat_id": self._chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": "HTML",
        }
        if reply_markup:
            payload["reply_markup"] = reply_markup
        try:
            resp = requests.post(
                f"{self._base_url}/editMessageText",
                json=payload,
                timeout=_API_TIMEOUT,
            )
            if not resp.json().get("ok"):
                logger.warning("editMessageText failed: %s", resp.json())
        except requests.RequestException as e:
            logger.warning("editMessageText error: %s", e)

    def _answer_callback(self, callback_query_id: str) -> None:
        try:
            requests.post(
                f"{self._base_url}/answerCallbackQuery",
                json={"callback_query_id": callback_query_id},
                timeout=_API_TIMEOUT,
            )
        except requests.RequestException:
            pass

    # ---------------------------------------------------------------------------
    # Update routing
    # ---------------------------------------------------------------------------

    def _process_update(self, update: dict) -> None:
        if "callback_query" in update:
            self._handle_callback(update["callback_query"])
        elif "message" in update:
            self._handle_message(update["message"])

    def _handle_message(self, message: dict) -> None:
        text = message.get("text", "").strip()
        chat_id = str(message["chat"]["id"])

        if not text:
            return

        # Check awaiting_input first
        if chat_id in self._awaiting_input:
            self._consume_awaited_input(chat_id, text)
            return

        if text.startswith("/"):
            self._handle_command(text)

    def _handle_command(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd == "/status":
            self._cmd_status()
        elif cmd == "/newpost":
            self._cmd_newpost(arg)
        elif cmd == "/history":
            self._cmd_history(arg)
        elif cmd == "/pause":
            self._cmd_pause()
        elif cmd == "/resume":
            self._cmd_resume()
        elif cmd == "/cancel":
            self._cmd_cancel()
        elif cmd == "/help":
            self._cmd_help()
        else:
            self._send(f"Unknown command: {cmd}\nSend /help for available commands.")

    # ---------------------------------------------------------------------------
    # Command handlers
    # ---------------------------------------------------------------------------

    def _cmd_status(self) -> None:
        status, pending_count = self._status.read()
        self._send(
            f"<b>Status:</b> {status}\n"
            f"<b>Pending approvals:</b> {pending_count}"
        )

    def _cmd_newpost(self, arg: str) -> None:
        # Expected: r/subreddit guidance text
        if not arg:
            self._send("Usage: /newpost r/subreddit your guidance here")
            return

        parts = arg.split(maxsplit=1)
        raw_sub = parts[0].lstrip("r/")
        guidance = parts[1] if len(parts) > 1 else ""

        if not raw_sub:
            self._send("Usage: /newpost r/subreddit your guidance here")
            return

        if not guidance:
            self._send("Please provide guidance after the subreddit name.\nUsage: /newpost r/subreddit your guidance here")
            return

        warning = ""
        normalized = [s.lower() for s in self._whitelisted]
        if raw_sub.lower() not in normalized:
            warning = (
                f"\n\n⚠️ r/{raw_sub} is not in your posting whitelist. "
                "Proposals will be generated but cannot be posted unless you add it to subreddits.json."
            )

        self._send(f"⏳ Got it. Researching r/{raw_sub}...{warning}")

        from agent import NewPostTask
        self._task_queue.put(NewPostTask(subreddit=raw_sub, guidance=guidance))

    def _cmd_history(self, arg: str) -> None:
        import db
        try:
            limit = int(arg) if arg else 10
            limit = max(1, min(limit, 50))
        except ValueError:
            limit = 10

        rows = db.get_history(limit)
        if not rows:
            self._send("No activity recorded yet.")
            return

        lines = [f"<b>Last {len(rows)} actions:</b>"]
        for r in rows:
            lines.append(
                f"\n• [{r['action']}] r/{r['subreddit']} — {r['thread_title'][:60]}\n"
                f"  {r['ai_model']} · {r['created_at'][:16]}"
            )
        self._send("\n".join(lines))

    def _cmd_pause(self) -> None:
        from agent import PauseTask
        self._task_queue.put(PauseTask())
        self._send("⏸ Scanning paused.")

    def _cmd_resume(self) -> None:
        from agent import ResumeTask
        self._task_queue.put(ResumeTask())
        self._send("▶️ Scanning resumed.")

    def _cmd_cancel(self) -> None:
        chat_id = str(self._chat_id)
        if chat_id in self._awaiting_input:
            del self._awaiting_input[chat_id]
            self._send("Cancelled.")
        else:
            self._send("Nothing to cancel.")

    def _cmd_help(self) -> None:
        self._send(
            "<b>Available commands:</b>\n"
            "/status — current agent status and pending count\n"
            "/newpost r/subreddit guidance — generate new post proposals\n"
            "/history N — last N actions (default 10)\n"
            "/pause — pause scanning\n"
            "/resume — resume scanning\n"
            "/cancel — cancel awaited input\n"
            "/help — show this message"
        )

    # ---------------------------------------------------------------------------
    # Awaited input consumption
    # ---------------------------------------------------------------------------

    def _consume_awaited_input(self, chat_id: str, text: str) -> None:
        ctx = self._awaiting_input.pop(chat_id)

        if ctx.kind == "edit_reply":
            pending = self._pending.get(ctx.ref_id)
            if not pending:
                self._send("That approval has expired.")
                return
            pending.edited_text = text
            self._send(
                f"Your edited reply:\n\n{text}",
                reply_markup=_inline_keyboard([
                    [("✅ Post edited", f"eok:{ctx.ref_id}"), ("❌ Cancel", f"ecn:{ctx.ref_id}")]
                ]),
            )

        elif ctx.kind == "refinement":
            session = self._pending_sessions.get(ctx.ref_id)
            if not session:
                self._send("That session has expired.")
                return
            session.refinement = text
            self._send(f"⏳ Refining proposals with your feedback...")
            from agent import RerunTask
            self._task_queue.put(RerunTask(session=session))

    # ---------------------------------------------------------------------------
    # Callback routing
    # ---------------------------------------------------------------------------

    def _handle_callback(self, callback_query: dict) -> None:
        self._answer_callback(callback_query["id"])
        data = callback_query.get("data", "")

        if data.startswith("app:"):
            self._cb_approve_reply(data[4:])
        elif data.startswith("skp:"):
            self._cb_skip_reply(data[4:])
        elif data.startswith("edt:"):
            self._cb_edit_reply(data[4:])
        elif data.startswith("eok:"):
            self._cb_confirm_edit(data[4:])
        elif data.startswith("ecn:"):
            self._cb_cancel_edit(data[4:])
        elif data.startswith("sel:"):
            self._cb_select_proposal(data[4:])
        elif data.startswith("pst:"):
            self._cb_post_selected(data[4:])
        elif data.startswith("rfn:"):
            self._cb_refine(data[4:])
        elif data.startswith("cnl:"):
            self._cb_cancel_session(data[4:])
        else:
            logger.warning("Unknown callback data: %s", data)

    # ---------------------------------------------------------------------------
    # Reply flow callbacks
    # ---------------------------------------------------------------------------

    def _cb_approve_reply(self, reddit_id: str) -> None:
        pending = self._pending.pop(reddit_id, None)
        if not pending:
            self._send("That approval has expired.")
            return
        from agent import PostApprovedTask
        self._task_queue.put(PostApprovedTask(item=pending.item, final_text=pending.draft, draft_text=pending.draft))
        self._update_pending_count()

    def _cb_skip_reply(self, reddit_id: str) -> None:
        pending = self._pending.pop(reddit_id, None)
        if not pending:
            return
        from agent import LogSkippedTask
        self._task_queue.put(LogSkippedTask(item=pending.item, draft_text=pending.draft))
        self._send(f"Skipped r/{pending.item.subreddit} — {pending.item.title[:60]}")
        self._update_pending_count()

    def _cb_edit_reply(self, reddit_id: str) -> None:
        if reddit_id not in self._pending:
            self._send("That approval has expired.")
            return
        self._awaiting_input[str(self._chat_id)] = AwaitingInputContext(
            kind="edit_reply", ref_id=reddit_id
        )
        self._send("Send your edited reply:")

    def _cb_confirm_edit(self, reddit_id: str) -> None:
        pending = self._pending.pop(reddit_id, None)
        if not pending or not pending.edited_text:
            self._send("That approval has expired.")
            return
        from agent import PostApprovedTask
        self._task_queue.put(PostApprovedTask(
            item=pending.item,
            final_text=pending.edited_text,
            draft_text=pending.draft,
            action="edited_posted",
        ))
        self._update_pending_count()

    def _cb_cancel_edit(self, reddit_id: str) -> None:
        pending = self._pending.pop(reddit_id, None)
        if not pending:
            return
        from agent import LogSkippedTask
        self._task_queue.put(LogSkippedTask(item=pending.item, draft_text=pending.draft))
        self._send("Edit cancelled — item skipped.")
        self._update_pending_count()

    # ---------------------------------------------------------------------------
    # New post flow callbacks
    # ---------------------------------------------------------------------------

    def _cb_select_proposal(self, payload: str) -> None:
        # payload: session_id:n
        parts = payload.split(":", 1)
        if len(parts) != 2:
            return
        session_id, idx_str = parts
        try:
            idx = int(idx_str)
        except ValueError:
            return

        session = self._pending_sessions.get(session_id)
        proposals = self._proposals_map.get(session_id)
        if not session or not proposals or idx >= len(proposals):
            self._send("That session has expired.")
            return

        proposal = proposals[idx]
        session.selected_proposal = proposal

        self._send(
            f"✅ You selected Proposal {idx + 1}.\n\n"
            f"<b>Title:</b> {proposal.title}\n\n"
            f"<b>Body:</b>\n{proposal.body}",
            reply_markup=_inline_keyboard([
                [
                    ("✅ Post it", f"pst:{session_id}"),
                    ("✏️ Refine", f"rfn:{session_id}"),
                    ("❌ Cancel", f"cnl:{session_id}"),
                ]
            ]),
        )

    def _cb_post_selected(self, session_id: str) -> None:
        session = self._pending_sessions.pop(session_id, None)
        self._proposals_map.pop(session_id, None)
        if not session or not session.selected_proposal:
            self._send("That session has expired.")
            return
        from agent import PostNewApprovedTask
        self._task_queue.put(PostNewApprovedTask(session=session))

    def _cb_refine(self, session_id: str) -> None:
        if session_id not in self._pending_sessions:
            self._send("That session has expired.")
            return
        self._awaiting_input[str(self._chat_id)] = AwaitingInputContext(
            kind="refinement", ref_id=session_id
        )
        self._send("Describe how to refine the proposal:")

    def _cb_cancel_session(self, session_id: str) -> None:
        self._pending_sessions.pop(session_id, None)
        self._proposals_map.pop(session_id, None)
        self._send("New post cancelled.")

    # ---------------------------------------------------------------------------
    # send_queue draining
    # ---------------------------------------------------------------------------

    def _drain_send_queue(self) -> None:
        while True:
            try:
                task = self._send_queue.get_nowait()
            except queue.Empty:
                break
            self._process_send_task(task)

    def _process_send_task(self, task) -> None:
        if isinstance(task, SendDraftTask):
            self._send_draft(task)
        elif isinstance(task, SendProposalsTask):
            self._send_proposals(task)
        elif isinstance(task, (SendMessageTask, SendConfirmTask)):
            self._send(task.text)
        else:
            logger.warning("Unknown send task type: %s", type(task))

    def _send_draft(self, task: SendDraftTask) -> None:
        item = task.item
        excerpt = item.body[:200] + "..." if len(item.body) > 200 else item.body
        text = (
            f"🔍 <b>r/{item.subreddit}</b> — new {item.type}\n"
            f"<b>{item.title}</b>\n"
            f"{excerpt}\n\n"
            f"📝 <b>Proposed reply:</b>\n{task.draft}\n\n"
            f'<a href="{item.url}">View on Reddit ↗</a>'
        )
        self._send(
            text,
            reply_markup=_inline_keyboard([
                [
                    ("✅ Post it", f"app:{item.id}"),
                    ("✏️ Edit", f"edt:{item.id}"),
                    ("❌ Skip", f"skp:{item.id}"),
                ]
            ]),
        )
        self._pending[item.id] = PendingReply(item=item, draft=task.draft)
        self._update_pending_count()

    def _send_proposals(self, task: SendProposalsTask) -> None:
        session = task.session
        proposals = task.proposals

        self._pending_sessions[session.id] = session
        self._proposals_map[session.id] = proposals

        lines = [f"📋 <b>{len(proposals)} proposals for r/{session.subreddit}</b>\n"]
        buttons = []

        for i, p in enumerate(proposals):
            lines.append(
                f"── Proposal {i + 1} ──\n"
                f"<b>{p.title}</b>\n"
                f"{p.body[:300]}{'...' if len(p.body) > 300 else ''}"
            )
            buttons.append((f"Select #{i + 1}", f"sel:{session.id}:{i}"))

        self._send("\n\n".join(lines), reply_markup=_inline_keyboard([buttons]))
        self._update_pending_count()

    # ---------------------------------------------------------------------------
    # Proactive status updates
    # ---------------------------------------------------------------------------

    def _maybe_send_status_update(self) -> None:
        status, _ = self._status.read()
        if status != self._last_status and status != "idle":
            self._send(f"⚙️ {status}")
            self._last_status = status
        elif status == "idle" and self._last_status not in ("idle", ""):
            self._last_status = status

    def _update_pending_count(self) -> None:
        count = len(self._pending) + len(self._pending_sessions)
        self._status.update(pending_count=count)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _inline_keyboard(rows: list[list[tuple[str, str]]]) -> dict:
    return {
        "inline_keyboard": [
            [{"text": label, "callback_data": data} for label, data in row]
            for row in rows
        ]
    }
