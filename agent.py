import logging
import queue
import threading
import time
from dataclasses import dataclass, field

import db
import config as cfg
import scanner
import drafter as drft
import poster
from drafter import SessionContext
from scanner import MatchedItem
from telegram_bot import (
    TelegramBot,
    SendDraftTask,
    SendProposalsTask,
    SendMessageTask,
    SendConfirmTask,
)
from tools import ToolRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Task types
# ---------------------------------------------------------------------------

@dataclass
class ScanTask:
    pass


@dataclass
class NewPostTask:
    subreddit: str
    guidance: str


@dataclass
class RerunTask:
    session: SessionContext


@dataclass
class PostApprovedTask:
    item: MatchedItem
    final_text: str
    draft_text: str
    action: str = "posted"


@dataclass
class PostNewApprovedTask:
    session: SessionContext


@dataclass
class LogSkippedTask:
    item: MatchedItem
    draft_text: str


@dataclass
class PauseTask:
    pass


@dataclass
class ResumeTask:
    pass


# ---------------------------------------------------------------------------
# AgentStatus
# ---------------------------------------------------------------------------

@dataclass
class AgentStatus:
    _status: str = field(default="idle", init=False)
    _pending_count: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def update(self, status: str | None = None, pending_count: int | None = None) -> None:
        with self._lock:
            if status is not None:
                self._status = status
            if pending_count is not None:
                self._pending_count = pending_count

    def read(self) -> tuple[str, int]:
        with self._lock:
            return self._status, self._pending_count


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class Worker:
    def __init__(
        self,
        task_queue: queue.Queue,
        send_queue: queue.Queue,
        agent_status: AgentStatus,
        reddit_config: cfg.RedditConfig,
        ai_config: cfg.AIConfig,
        scan_config: cfg.ScanConfig,
        safety_config: cfg.SafetyConfig,
        agentic_config: cfg.AgenticConfig,
        subreddits: list[cfg.SubredditEntry],
        keyword_config: cfg.KeywordConfig,
        reply_prompt: cfg.AssembledPrompt,
        newpost_prompt: cfg.AssembledPrompt,
    ) -> None:
        self._task_queue = task_queue
        self._send_queue = send_queue
        self._status = agent_status
        self._ai_config = ai_config
        self._scan_config = scan_config
        self._safety_config = safety_config
        self._agentic_config = agentic_config
        self._subreddits = subreddits
        self._keyword_config = keyword_config
        self._reply_prompt = reply_prompt
        self._newpost_prompt = newpost_prompt
        self._whitelisted = [s.name for s in subreddits]

        self._reddit = scanner.build_reddit(reddit_config)
        self._llm = drft.LLMClient(ai_config)
        self._tool_registry = ToolRegistry(self._reddit)

        self._paused = False
        self._last_scan: float = 0.0

    def run(self) -> None:
        logger.info("Worker thread started")
        self._task_queue.put(ScanTask())

        while True:
            self._maybe_enqueue_scan()

            try:
                task = self._task_queue.get(timeout=1)
            except queue.Empty:
                continue

            try:
                self._process(task)
            except Exception as e:
                logger.error("Worker task error: %s", e, exc_info=True)
                self._send_queue.put(SendMessageTask(f"⚠️ Agent error: {e} — check logs"))
                self._status.update(status="idle")

    def _maybe_enqueue_scan(self) -> None:
        if self._paused:
            return
        elapsed = time.monotonic() - self._last_scan
        if elapsed >= self._scan_config.poll_interval:
            self._task_queue.put(ScanTask())
            self._last_scan = time.monotonic()

    def _process(self, task) -> None:
        if isinstance(task, ScanTask):
            self._handle_scan()
        elif isinstance(task, NewPostTask):
            self._handle_new_post(task)
        elif isinstance(task, RerunTask):
            self._handle_rerun(task)
        elif isinstance(task, PostApprovedTask):
            self._handle_post_approved(task)
        elif isinstance(task, PostNewApprovedTask):
            self._handle_post_new_approved(task)
        elif isinstance(task, LogSkippedTask):
            self._handle_log_skipped(task)
        elif isinstance(task, PauseTask):
            self._paused = True
            logger.info("Scanning paused")
        elif isinstance(task, ResumeTask):
            self._paused = False
            logger.info("Scanning resumed")
        else:
            logger.warning("Unknown task type: %s", type(task))

    # ---------------------------------------------------------------------------
    # Task handlers
    # ---------------------------------------------------------------------------

    def _handle_scan(self) -> None:
        self._status.update(status="scanning...")
        try:
            items = scanner.scan(
                self._reddit,
                self._subreddits,
                self._keyword_config,
                self._scan_config,
            )
        except scanner.ScanError as e:
            raise RuntimeError(f"Scan failed: {e}") from e

        for item in items:
            try:
                draft = drft.simple_draft(item, self._reply_prompt, self._llm)
            except drft.DraftError as e:
                logger.warning("Draft failed for %s: %s", item.id, e)
                continue
            self._send_queue.put(SendDraftTask(item=item, draft=draft))

        self._status.update(status="idle")

    def _handle_new_post(self, task: NewPostTask) -> None:
        self._status.update(status=f"researching r/{task.subreddit}...")
        session = SessionContext(guidance=task.guidance, subreddit=task.subreddit)
        proposals = drft.agentic_draft(
            session=session,
            prompt=self._newpost_prompt,
            tool_registry=self._tool_registry,
            ai_config=self._ai_config,
            agentic_config=self._agentic_config,
            llm=self._llm,
            max_tool_calls=self._agentic_config.max_tool_calls,
        )
        self._send_queue.put(SendProposalsTask(session=session, proposals=proposals))
        self._status.update(status="idle")

    def _handle_rerun(self, task: RerunTask) -> None:
        session = task.session
        self._status.update(status=f"refining proposals for r/{session.subreddit}...")
        session.tool_call_count = 0
        # Append the refinement as a new user message so the model sees full context
        if session.refinement:
            session.messages.append({
                "role": "user",
                "content": f"User refinement request: {session.refinement}",
            })
        proposals = drft.agentic_draft(
            session=session,
            prompt=self._newpost_prompt,
            tool_registry=self._tool_registry,
            ai_config=self._ai_config,
            agentic_config=self._agentic_config,
            llm=self._llm,
            max_tool_calls=self._agentic_config.max_tool_calls_rerun,
        )
        self._send_queue.put(SendProposalsTask(session=session, proposals=proposals))
        self._status.update(status="idle")

    def _handle_post_approved(self, task: PostApprovedTask) -> None:
        try:
            poster.post_reply(
                item=task.item,
                text=task.final_text,
                reddit=self._reddit,
                safety_config=self._safety_config,
                ai_provider=self._ai_config.provider,
                ai_model=self._ai_config.model,
                draft_text=task.draft_text,
                action=task.action,
            )
            self._send_queue.put(SendConfirmTask(
                f"✅ Posted to r/{task.item.subreddit}.\n{task.item.url}"
            ))
        except poster.PostingError as e:
            logger.warning("Posting failed: %s", e)
            self._send_queue.put(SendMessageTask(f"❌ Could not post: {e}"))
            db.log_activity(
                reddit_id=task.item.id,
                thread_id=task.item.thread_id,
                item_type=task.item.type,
                subreddit=task.item.subreddit,
                thread_title=task.item.title,
                thread_url=task.item.url,
                action="error",
                ai_provider=self._ai_config.provider,
                ai_model=self._ai_config.model,
                draft_text=task.draft_text,
                final_text=None,
            )

    def _handle_post_new_approved(self, task: PostNewApprovedTask) -> None:
        session = task.session
        proposal = session.selected_proposal
        if not proposal:
            logger.error("PostNewApprovedTask with no selected_proposal (session %s)", session.id)
            return

        draft_text = f"Title: {proposal.title}\n\nBody: {proposal.body}"
        try:
            poster.post_new(
                subreddit=session.subreddit,
                title=proposal.title,
                body=proposal.body,
                reddit=self._reddit,
                safety_config=self._safety_config,
                whitelisted_subreddits=self._whitelisted,
                ai_provider=self._ai_config.provider,
                ai_model=self._ai_config.model,
                draft_text=draft_text,
            )
            self._send_queue.put(SendConfirmTask(
                f"✅ New post submitted to r/{session.subreddit}.\nTitle: {proposal.title}"
            ))
        except poster.PostingError as e:
            logger.warning("New post failed: %s", e)
            self._send_queue.put(SendMessageTask(f"❌ Could not post: {e}"))
            db.log_activity(
                reddit_id=None,
                thread_id=None,
                item_type="new_post",
                subreddit=session.subreddit,
                thread_title=proposal.title,
                thread_url=None,
                action="error",
                ai_provider=self._ai_config.provider,
                ai_model=self._ai_config.model,
                draft_text=draft_text,
                final_text=None,
            )

    def _handle_log_skipped(self, task: LogSkippedTask) -> None:
        db.log_activity(
            reddit_id=task.item.id,
            thread_id=task.item.thread_id,
            item_type=task.item.type,
            subreddit=task.item.subreddit,
            thread_title=task.item.title,
            thread_url=task.item.url,
            action="skipped",
            ai_provider=self._ai_config.provider,
            ai_model=self._ai_config.model,
            draft_text=task.draft_text,
            final_text=None,
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # Load and validate all config at startup — fail loudly if anything is missing
    try:
        reddit_config = cfg.load_reddit_config()
        ai_config = cfg.load_ai_config()
        tg_config = cfg.load_telegram_config()
        scan_config = cfg.load_scan_config()
        safety_config = cfg.load_safety_config()
        agentic_config = cfg.load_agentic_config()
        subreddits = cfg.load_subreddits(scan_config)
        keyword_config = cfg.load_keywords()
        reply_prompt = cfg.load_reply_prompt()
        newpost_prompt = cfg.load_newpost_prompt()
    except cfg.ConfigError as e:
        logger.critical("Configuration error: %s", e)
        raise SystemExit(1) from e

    db.init_db()

    task_queue: queue.Queue = queue.Queue()
    send_queue: queue.Queue = queue.Queue()
    agent_status = AgentStatus()

    worker = Worker(
        task_queue=task_queue,
        send_queue=send_queue,
        agent_status=agent_status,
        reddit_config=reddit_config,
        ai_config=ai_config,
        scan_config=scan_config,
        safety_config=safety_config,
        agentic_config=agentic_config,
        subreddits=subreddits,
        keyword_config=keyword_config,
        reply_prompt=reply_prompt,
        newpost_prompt=newpost_prompt,
    )

    bot = TelegramBot(
        tg_config=tg_config,
        task_queue=task_queue,
        send_queue=send_queue,
        agent_status=agent_status,
        whitelisted_subreddits=[s.name for s in subreddits],
    )

    worker_thread = threading.Thread(target=worker.run, name="Worker", daemon=False)
    telegram_thread = threading.Thread(target=bot.run, name="Telegram", daemon=False)

    worker_thread.start()
    telegram_thread.start()

    logger.info("Agent started — worker and Telegram threads running")

    try:
        while worker_thread.is_alive() and telegram_thread.is_alive():
            time.sleep(2)
    except KeyboardInterrupt:
        logger.info("Shutdown signal received")

    if not worker_thread.is_alive():
        logger.critical("Worker thread died unexpectedly")
    if not telegram_thread.is_alive():
        logger.critical("Telegram thread died unexpectedly")


if __name__ == "__main__":
    main()
