"""Start/resume helpers for the scheduling workflow, plus shared
interrupt-detection utilities used by both graphs."""

import logging
import uuid
from typing import Any

from langgraph.types import Command

from agent.workflow import _initial_state, workflow

logger = logging.getLogger(__name__)


def new_thread_id(prefix: str = "wf") -> str:
    """Generate a unique thread id (memory addresses are not ids)."""

    return f"{prefix}-{uuid.uuid4().hex}"


def was_interrupted(result: dict[str, Any]) -> bool:
    """True when a graph invoke paused at an interrupt()."""

    return bool(result.get("__interrupt__"))


def get_interrupt_value(result: dict[str, Any]) -> Any:
    """Return the payload passed to the first active interrupt(), if any."""

    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    return getattr(interrupts[0], "value", None)


def start_workflow(thread_id: str, date: str, duration_hours: int):
    """Run the scheduling workflow until it pauses for approval or ends."""

    config = {"configurable": {"thread_id": thread_id}}

    return workflow.invoke(
        _initial_state(date, duration_hours),
        config=config,
    )


def resume_workflow(
    thread_id: str,
    approved: bool,
    selected_slot: dict | None = None,
):
    """Resume a paused scheduling workflow with the user's decision."""

    config = {"configurable": {"thread_id": thread_id}}

    return workflow.invoke(
        Command(
            resume={
                "approved": approved,
                "selected_slot": selected_slot or {},
            }
        ),
        config=config,
    )