"""Voice, Telegram, and HUD notification formatters for the Perla Orchestrator."""

from __future__ import annotations

from perla.orchestrator.models import OrchestratorTask
from perla.orchestrator.pool import WorkerPool
from perla.tts.text_cleaner import condense_for_speech
from perla.utils.logging_manager import redact_secrets

_STATUS_BADGES: dict[str, tuple[str, str]] = {
    "queued": ("⏳", "Queued"),
    "running": ("⚙️", "Running"),
    "completed": ("✅", "Completed"),
    "failed": ("❌", "Failed"),
    "cancelled": ("🛑", "Cancelled"),
}


class OrchestratorNotifier:
    """Formats redacted voice acks, spoken summaries, Telegram markdown, and HUD pills."""

    @staticmethod
    def format_spawn_ack(task: OrchestratorTask) -> str:
        """Return a crisp 1-sentence Roman Hinglish acknowledgment upon task spawn."""
        return (
            f"Task #{task.task_id} background worker ko de diya hai — "
            "aap aage baat kar sakte hain, complete hote hi bataungi!"
        )

    @staticmethod
    def format_completion_speech(
        task: OrchestratorTask,
        *,
        mode: str = "normal",
    ) -> str:
        """Return a crisp, secret-redacted spoken summary for TTS announcement."""
        data = task.to_dict()
        tid = data["task_id"]
        status = data["status"]
        safe_title = data["title"]

        if status == "completed":
            raw_summary = data["summary"]
            condensed = condense_for_speech(
                raw_summary,
                mode=mode,
                max_sentences=2,
                max_chars=220,
            )
            if condensed:
                out = f"Task #{tid} complete ho gaya hai. {condensed}"
            else:
                out = f"Task #{tid} complete ho gaya hai: {safe_title}."
        elif status == "failed":
            raw_err = data["error"] or "Unknown error"
            condensed_err = condense_for_speech(
                raw_err,
                mode=mode,
                max_sentences=1,
                max_chars=160,
            )
            if condensed_err:
                out = f"Task #{tid} fail ho gaya hai. {condensed_err}"
            else:
                out = f"Task #{tid} fail ho gaya hai."
        elif status == "cancelled":
            out = f"Task #{tid} cancel ho gaya hai."
        else:
            out = f"Task #{tid} abhi {status} hai."

        return redact_secrets(out)

    @staticmethod
    def format_telegram_update(task: OrchestratorTask) -> str:
        """Return a clean, secret-redacted markdown status update for Telegram."""
        data = task.to_dict()
        tid = data["task_id"]
        status = data["status"]
        icon, label = _STATUS_BADGES.get(status, ("ℹ️", status.title()))
        title = data["title"]
        elapsed = data["elapsed_seconds"]

        lines = [
            f"{icon} **Task #{tid} — {label}**",
            f"_{title}_",
            f"Kind: `{data['kind']}` | Worker: `{data['worker_type']}` | Elapsed: `{elapsed:.1f}s`",
        ]

        body = ""
        if status == "completed" and data["summary"]:
            body = data["summary"]
        elif status == "failed" and data["error"]:
            body = f"Error: {data['error']}"
        elif data["progress"]:
            body = data["progress"]

        if body:
            clipped = body if len(body) <= 1200 else body[:1199].rstrip() + "…"
            lines.append("")
            lines.append(clipped)

        return redact_secrets("\n".join(lines))

    @staticmethod
    def format_hud_pill(pool: WorkerPool) -> str:
        """Return a concise HUD badge string (or empty string when idle)."""
        active = pool.active_count()
        if active <= 0:
            return ""
        if active == 1:
            return "1 worker running"
        return f"{active} workers running"
