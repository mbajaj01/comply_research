import queue
import threading
from unittest.mock import MagicMock, patch, call

import pytest

import db
from drafter import Proposal, SessionContext
from scanner import MatchedItem
from telegram_bot import (
    AwaitingInputContext,
    PendingReply,
    SendConfirmTask,
    SendDraftTask,
    SendMessageTask,
    SendProposalsTask,
    TelegramBot,
    _inline_keyboard,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()


@pytest.fixture
def tg_config():
    cfg = MagicMock()
    cfg.token = "123:TEST"
    cfg.chat_id = "456"
    return cfg


@pytest.fixture
def agent_status():
    from agent import AgentStatus
    return AgentStatus()


@pytest.fixture
def task_queue():
    return queue.Queue()


@pytest.fixture
def send_queue():
    return queue.Queue()


@pytest.fixture
def bot(tg_config, task_queue, send_queue, agent_status):
    b = TelegramBot(
        tg_config=tg_config,
        task_queue=task_queue,
        send_queue=send_queue,
        agent_status=agent_status,
        whitelisted_subreddits=["SaaS", "startups"],
    )
    b._send = MagicMock(return_value={"message_id": 99})
    return b


@pytest.fixture
def post_item():
    return MatchedItem(
        id="abc123", type="post", title="Contract help",
        body="We need contract management", subreddit="SaaS",
        url="https://reddit.com/r/SaaS/abc", score=5, thread_id="abc123",
    )


@pytest.fixture
def comment_item():
    return MatchedItem(
        id="xyz789", type="comment", title="Parent title",
        body="comment body", subreddit="SaaS",
        url="https://reddit.com/r/SaaS/xyz", score=2, thread_id="parent456",
    )


@pytest.fixture
def session():
    s = SessionContext(guidance="write a post", subreddit="SaaS")
    s.id = "sess0001"
    return s


@pytest.fixture
def proposals():
    return [
        Proposal(title="Title 1", body="Body 1"),
        Proposal(title="Title 2", body="Body 2"),
        Proposal(title="Title 3", body="Body 3"),
    ]


# ---------------------------------------------------------------------------
# _inline_keyboard helper
# ---------------------------------------------------------------------------

def test_inline_keyboard_structure():
    kb = _inline_keyboard([[("Yes", "yes"), ("No", "no")]])
    assert "inline_keyboard" in kb
    assert kb["inline_keyboard"][0][0] == {"text": "Yes", "callback_data": "yes"}
    assert kb["inline_keyboard"][0][1] == {"text": "No", "callback_data": "no"}


def test_inline_keyboard_multiple_rows():
    kb = _inline_keyboard([
        [("A", "a")],
        [("B", "b"), ("C", "c")],
    ])
    assert len(kb["inline_keyboard"]) == 2
    assert len(kb["inline_keyboard"][1]) == 2


# ---------------------------------------------------------------------------
# send_queue draining — SendDraftTask
# ---------------------------------------------------------------------------

def test_drain_send_queue_draft_sends_message_and_stores_pending(bot, post_item, send_queue):
    send_queue.put(SendDraftTask(item=post_item, draft="Here is a reply"))
    bot._drain_send_queue()
    bot._send.assert_called_once()
    assert "abc123" in bot._pending
    assert bot._pending["abc123"].draft == "Here is a reply"


def test_drain_send_queue_draft_message_contains_subreddit_and_title(bot, post_item, send_queue):
    send_queue.put(SendDraftTask(item=post_item, draft="My reply"))
    bot._drain_send_queue()
    sent_text = bot._send.call_args[0][0]
    assert "SaaS" in sent_text
    assert "Contract help" in sent_text


def test_drain_send_queue_draft_message_contains_reply_text(bot, post_item, send_queue):
    send_queue.put(SendDraftTask(item=post_item, draft="Specific reply content"))
    bot._drain_send_queue()
    sent_text = bot._send.call_args[0][0]
    assert "Specific reply content" in sent_text


def test_drain_send_queue_draft_has_approve_skip_edit_buttons(bot, post_item, send_queue):
    send_queue.put(SendDraftTask(item=post_item, draft="reply"))
    bot._drain_send_queue()
    markup = bot._send.call_args[1]["reply_markup"]
    all_callback_data = [btn["callback_data"] for row in markup["inline_keyboard"] for btn in row]
    assert f"app:abc123" in all_callback_data
    assert f"skp:abc123" in all_callback_data
    assert f"edt:abc123" in all_callback_data


# ---------------------------------------------------------------------------
# send_queue draining — SendProposalsTask
# ---------------------------------------------------------------------------

def test_drain_send_queue_proposals_stores_session_and_proposals(bot, session, proposals, send_queue):
    send_queue.put(SendProposalsTask(session=session, proposals=proposals))
    bot._drain_send_queue()
    assert "sess0001" in bot._pending_sessions
    assert "sess0001" in bot._proposals_map
    assert len(bot._proposals_map["sess0001"]) == 3


def test_drain_send_queue_proposals_message_contains_all_titles(bot, session, proposals, send_queue):
    send_queue.put(SendProposalsTask(session=session, proposals=proposals))
    bot._drain_send_queue()
    sent_text = bot._send.call_args[0][0]
    assert "Title 1" in sent_text
    assert "Title 2" in sent_text
    assert "Title 3" in sent_text


def test_drain_send_queue_proposals_has_select_buttons(bot, session, proposals, send_queue):
    send_queue.put(SendProposalsTask(session=session, proposals=proposals))
    bot._drain_send_queue()
    markup = bot._send.call_args[1]["reply_markup"]
    all_data = [btn["callback_data"] for row in markup["inline_keyboard"] for btn in row]
    assert f"sel:sess0001:0" in all_data
    assert f"sel:sess0001:1" in all_data
    assert f"sel:sess0001:2" in all_data


# ---------------------------------------------------------------------------
# send_queue draining — SendMessageTask / SendConfirmTask
# ---------------------------------------------------------------------------

def test_drain_send_queue_plain_message(bot, send_queue):
    send_queue.put(SendMessageTask("Hello, world!"))
    bot._drain_send_queue()
    bot._send.assert_called_once_with("Hello, world!")


def test_drain_send_queue_confirm_task(bot, send_queue):
    send_queue.put(SendConfirmTask("✅ Posted!"))
    bot._drain_send_queue()
    bot._send.assert_called_once_with("✅ Posted!")


def test_drain_send_queue_drains_all_items(bot, send_queue):
    for i in range(5):
        send_queue.put(SendMessageTask(f"msg {i}"))
    bot._drain_send_queue()
    assert bot._send.call_count == 5
    assert send_queue.empty()


# ---------------------------------------------------------------------------
# Callback: approve reply (app:)
# ---------------------------------------------------------------------------

def test_cb_approve_reply_enqueues_post_task(bot, task_queue, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="draft text")
    bot._handle_callback({"id": "cq1", "data": "app:abc123"})
    task = task_queue.get_nowait()
    from agent import PostApprovedTask
    assert isinstance(task, PostApprovedTask)
    assert task.final_text == "draft text"
    assert task.action == "posted"


def test_cb_approve_reply_removes_from_pending(bot, task_queue, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="draft")
    bot._handle_callback({"id": "cq1", "data": "app:abc123"})
    assert "abc123" not in bot._pending


def test_cb_approve_reply_expired_sends_message(bot):
    bot._handle_callback({"id": "cq1", "data": "app:nonexistent"})
    bot._send.assert_called_once()
    assert "expired" in bot._send.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Callback: skip reply (skp:)
# ---------------------------------------------------------------------------

def test_cb_skip_reply_enqueues_log_skipped_task(bot, task_queue, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="draft")
    bot._handle_callback({"id": "cq1", "data": "skp:abc123"})
    from agent import LogSkippedTask
    task = task_queue.get_nowait()
    assert isinstance(task, LogSkippedTask)


def test_cb_skip_reply_removes_from_pending(bot, task_queue, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="draft")
    bot._handle_callback({"id": "cq1", "data": "skp:abc123"})
    assert "abc123" not in bot._pending


def test_cb_skip_reply_noop_if_expired(bot, task_queue):
    bot._handle_callback({"id": "cq1", "data": "skp:nonexistent"})
    assert task_queue.empty()


# ---------------------------------------------------------------------------
# Callback: edit reply (edt:)
# ---------------------------------------------------------------------------

def test_cb_edit_reply_sets_awaiting_input(bot, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="draft")
    bot._handle_callback({"id": "cq1", "data": "edt:abc123"})
    assert "456" in bot._awaiting_input
    ctx = bot._awaiting_input["456"]
    assert ctx.kind == "edit_reply"
    assert ctx.ref_id == "abc123"


def test_cb_edit_reply_sends_prompt(bot, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="draft")
    bot._handle_callback({"id": "cq1", "data": "edt:abc123"})
    bot._send.assert_called_once()


def test_cb_edit_reply_expired_sends_message(bot):
    bot._handle_callback({"id": "cq1", "data": "edt:nonexistent"})
    assert "expired" in bot._send.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Awaited input: edit_reply
# ---------------------------------------------------------------------------

def test_awaited_edit_reply_shows_confirm_buttons(bot, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="original")
    bot._awaiting_input["456"] = AwaitingInputContext(kind="edit_reply", ref_id="abc123")
    bot._handle_message({"chat": {"id": 456}, "text": "My edited reply"})
    sent_text = bot._send.call_args[0][0]
    assert "My edited reply" in sent_text
    markup = bot._send.call_args[1]["reply_markup"]
    all_data = [btn["callback_data"] for row in markup["inline_keyboard"] for btn in row]
    assert "eok:abc123" in all_data
    assert "ecn:abc123" in all_data


def test_awaited_edit_reply_stores_edited_text(bot, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="original")
    bot._awaiting_input["456"] = AwaitingInputContext(kind="edit_reply", ref_id="abc123")
    bot._handle_message({"chat": {"id": 456}, "text": "Edited content"})
    assert bot._pending["abc123"].edited_text == "Edited content"


def test_awaited_edit_reply_clears_awaiting_input(bot, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="original")
    bot._awaiting_input["456"] = AwaitingInputContext(kind="edit_reply", ref_id="abc123")
    bot._handle_message({"chat": {"id": 456}, "text": "New text"})
    assert "456" not in bot._awaiting_input


# ---------------------------------------------------------------------------
# Callback: confirm edit (eok:) / cancel edit (ecn:)
# ---------------------------------------------------------------------------

def test_cb_confirm_edit_enqueues_post_task_with_edited_text(bot, task_queue, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="original", edited_text="edited")
    bot._handle_callback({"id": "cq1", "data": "eok:abc123"})
    from agent import PostApprovedTask
    task = task_queue.get_nowait()
    assert isinstance(task, PostApprovedTask)
    assert task.final_text == "edited"
    assert task.action == "edited_posted"


def test_cb_cancel_edit_enqueues_log_skipped(bot, task_queue, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="d", edited_text="e")
    bot._handle_callback({"id": "cq1", "data": "ecn:abc123"})
    from agent import LogSkippedTask
    task = task_queue.get_nowait()
    assert isinstance(task, LogSkippedTask)


# ---------------------------------------------------------------------------
# Callback: select proposal (sel:)
# ---------------------------------------------------------------------------

def test_cb_select_proposal_shows_selected_with_post_refine_cancel(bot, task_queue, session, proposals):
    bot._pending_sessions["sess0001"] = session
    bot._proposals_map["sess0001"] = proposals
    bot._handle_callback({"id": "cq1", "data": "sel:sess0001:1"})
    sent_text = bot._send.call_args[0][0]
    assert "Title 2" in sent_text
    markup = bot._send.call_args[1]["reply_markup"]
    all_data = [btn["callback_data"] for row in markup["inline_keyboard"] for btn in row]
    assert "pst:sess0001" in all_data
    assert "rfn:sess0001" in all_data
    assert "cnl:sess0001" in all_data


def test_cb_select_proposal_stores_selected_on_session(bot, session, proposals):
    bot._pending_sessions["sess0001"] = session
    bot._proposals_map["sess0001"] = proposals
    bot._handle_callback({"id": "cq1", "data": "sel:sess0001:2"})
    assert session.selected_proposal.title == "Title 3"


def test_cb_select_proposal_expired_session_sends_message(bot):
    bot._handle_callback({"id": "cq1", "data": "sel:nonexistent:0"})
    assert "expired" in bot._send.call_args[0][0].lower()


def test_cb_select_proposal_out_of_range_index(bot, session, proposals):
    bot._pending_sessions["sess0001"] = session
    bot._proposals_map["sess0001"] = proposals
    bot._handle_callback({"id": "cq1", "data": "sel:sess0001:99"})
    assert "expired" in bot._send.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Callback: post selected (pst:)
# ---------------------------------------------------------------------------

def test_cb_post_selected_enqueues_post_new_approved(bot, task_queue, session, proposals):
    session.selected_proposal = proposals[0]
    bot._pending_sessions["sess0001"] = session
    bot._proposals_map["sess0001"] = proposals
    bot._handle_callback({"id": "cq1", "data": "pst:sess0001"})
    from agent import PostNewApprovedTask
    task = task_queue.get_nowait()
    assert isinstance(task, PostNewApprovedTask)
    assert task.session.selected_proposal.title == "Title 1"


def test_cb_post_selected_removes_session(bot, task_queue, session, proposals):
    session.selected_proposal = proposals[0]
    bot._pending_sessions["sess0001"] = session
    bot._proposals_map["sess0001"] = proposals
    bot._handle_callback({"id": "cq1", "data": "pst:sess0001"})
    assert "sess0001" not in bot._pending_sessions
    assert "sess0001" not in bot._proposals_map


def test_cb_post_selected_expired_sends_message(bot):
    bot._handle_callback({"id": "cq1", "data": "pst:nonexistent"})
    assert "expired" in bot._send.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Callback: refine (rfn:)
# ---------------------------------------------------------------------------

def test_cb_refine_sets_awaiting_input(bot, session, proposals):
    bot._pending_sessions["sess0001"] = session
    bot._proposals_map["sess0001"] = proposals
    bot._handle_callback({"id": "cq1", "data": "rfn:sess0001"})
    assert "456" in bot._awaiting_input
    assert bot._awaiting_input["456"].kind == "refinement"
    assert bot._awaiting_input["456"].ref_id == "sess0001"


def test_cb_refine_expired_sends_message(bot):
    bot._handle_callback({"id": "cq1", "data": "rfn:nonexistent"})
    assert "expired" in bot._send.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Awaited input: refinement
# ---------------------------------------------------------------------------

def test_awaited_refinement_sets_refinement_on_session_and_enqueues_rerun(
    bot, task_queue, session, proposals
):
    bot._pending_sessions["sess0001"] = session
    bot._awaiting_input["456"] = AwaitingInputContext(kind="refinement", ref_id="sess0001")
    bot._handle_message({"chat": {"id": 456}, "text": "Make it shorter"})
    assert session.refinement == "Make it shorter"
    from agent import RerunTask
    task = task_queue.get_nowait()
    assert isinstance(task, RerunTask)
    assert task.session is session


def test_awaited_refinement_clears_awaiting_input(bot, task_queue, session):
    bot._pending_sessions["sess0001"] = session
    bot._awaiting_input["456"] = AwaitingInputContext(kind="refinement", ref_id="sess0001")
    bot._handle_message({"chat": {"id": 456}, "text": "instruction"})
    assert "456" not in bot._awaiting_input


# ---------------------------------------------------------------------------
# Callback: cancel session (cnl:)
# ---------------------------------------------------------------------------

def test_cb_cancel_session_removes_session(bot, session, proposals):
    bot._pending_sessions["sess0001"] = session
    bot._proposals_map["sess0001"] = proposals
    bot._handle_callback({"id": "cq1", "data": "cnl:sess0001"})
    assert "sess0001" not in bot._pending_sessions
    assert "sess0001" not in bot._proposals_map


def test_cb_cancel_session_sends_confirmation(bot, session):
    bot._pending_sessions["sess0001"] = session
    bot._handle_callback({"id": "cq1", "data": "cnl:sess0001"})
    bot._send.assert_called_once()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def test_cmd_status_shows_status_and_pending(bot, agent_status):
    agent_status.update(status="scanning...", pending_count=3)
    bot._handle_command("/status")
    sent = bot._send.call_args[0][0]
    assert "scanning..." in sent
    assert "3" in sent


def test_cmd_help_lists_all_commands(bot):
    bot._handle_command("/help")
    sent = bot._send.call_args[0][0]
    for cmd in ["/status", "/newpost", "/history", "/pause", "/resume", "/cancel", "/help"]:
        assert cmd in sent


def test_cmd_newpost_valid_enqueues_task(bot, task_queue):
    bot._handle_command("/newpost r/SaaS write a post about contracts")
    from agent import NewPostTask
    task = task_queue.get_nowait()
    assert isinstance(task, NewPostTask)
    assert task.subreddit == "SaaS"
    assert task.guidance == "write a post about contracts"


def test_cmd_newpost_strips_r_prefix(bot, task_queue):
    bot._handle_command("/newpost SaaS write something")
    from agent import NewPostTask
    task = task_queue.get_nowait()
    assert task.subreddit == "SaaS"


def test_cmd_newpost_warns_if_subreddit_not_whitelisted(bot, task_queue):
    bot._handle_command("/newpost r/AskReddit write something")
    sent_calls = [call[0][0] for call in bot._send.call_args_list]
    combined = " ".join(sent_calls)
    assert "whitelist" in combined.lower() or "⚠️" in combined


def test_cmd_newpost_no_subreddit_sends_usage(bot, task_queue):
    bot._handle_command("/newpost")
    bot._send.assert_called_once()
    assert task_queue.empty()


def test_cmd_newpost_no_guidance_sends_usage(bot, task_queue):
    bot._handle_command("/newpost r/SaaS")
    bot._send.assert_called_once()
    assert task_queue.empty()


def test_cmd_pause_enqueues_pause_task(bot, task_queue):
    bot._handle_command("/pause")
    from agent import PauseTask
    task = task_queue.get_nowait()
    assert isinstance(task, PauseTask)


def test_cmd_resume_enqueues_resume_task(bot, task_queue):
    bot._handle_command("/resume")
    from agent import ResumeTask
    task = task_queue.get_nowait()
    assert isinstance(task, ResumeTask)


def test_cmd_cancel_clears_awaiting_input(bot):
    bot._awaiting_input["456"] = AwaitingInputContext(kind="edit_reply", ref_id="x")
    bot._handle_command("/cancel")
    assert "456" not in bot._awaiting_input
    bot._send.assert_called_once()


def test_cmd_cancel_when_nothing_pending_sends_message(bot):
    bot._handle_command("/cancel")
    bot._send.assert_called_once()
    assert "nothing" in bot._send.call_args[0][0].lower()


def test_cmd_history_no_data_sends_empty_message(bot):
    bot._handle_command("/history 5")
    bot._send.assert_called_once()
    sent = bot._send.call_args[0][0].lower()
    assert "no activity" in sent or "recorded" in sent


def test_cmd_history_shows_records(bot):
    db.log_activity(
        reddit_id="r1", thread_id="r1", item_type="post",
        subreddit="SaaS", thread_title="Some post title",
        thread_url="u", action="posted",
        ai_provider="anthropic", ai_model="model",
        draft_text="d", final_text="f",
    )
    bot._handle_command("/history 5")
    sent = bot._send.call_args[0][0]
    assert "SaaS" in sent
    assert "Some post title" in sent


def test_unknown_command_sends_message(bot):
    bot._handle_command("/unknowncmd")
    bot._send.assert_called_once()
    assert "unknown" in bot._send.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Free text routing
# ---------------------------------------------------------------------------

def test_free_text_without_awaiting_input_ignored(bot, task_queue):
    bot._handle_message({"chat": {"id": 456}, "text": "just chatting"})
    assert task_queue.empty()
    bot._send.assert_not_called()


def test_free_text_with_awaiting_input_consumed_not_routed_as_command(bot, task_queue, post_item):
    bot._pending["abc123"] = PendingReply(item=post_item, draft="d")
    bot._awaiting_input["456"] = AwaitingInputContext(kind="edit_reply", ref_id="abc123")
    # Even though it starts with "/" it should be consumed as edit text
    bot._handle_message({"chat": {"id": 456}, "text": "/status"})
    # awaiting input consumed — not routed as a command
    assert bot._pending["abc123"].edited_text == "/status"
    assert "456" not in bot._awaiting_input


# ---------------------------------------------------------------------------
# AgentStatus proactive updates
# ---------------------------------------------------------------------------

def test_proactive_status_update_sent_when_status_changes(bot, agent_status):
    agent_status.update(status="scanning...")
    bot._maybe_send_status_update()
    bot._send.assert_called_once()
    assert "scanning..." in bot._send.call_args[0][0]


def test_proactive_status_not_resent_if_unchanged(bot, agent_status):
    agent_status.update(status="scanning...")
    bot._maybe_send_status_update()
    bot._send.reset_mock()
    bot._maybe_send_status_update()
    bot._send.assert_not_called()


def test_proactive_status_not_sent_when_idle(bot, agent_status):
    agent_status.update(status="idle")
    bot._maybe_send_status_update()
    bot._send.assert_not_called()
