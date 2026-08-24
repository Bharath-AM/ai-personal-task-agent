"""Deterministic scheduling workflow (LangGraph).

Flow:
    find_task -> find_free_time -> ask_for_approval (interrupt)
              -> create_event -> update_task -> END

Error paths short-circuit to END via conditional edges so we never call
the Calendar API after a task lookup failure and never show a misleading
approval card in the UI.

The graph pauses at ask_for_approval; the UI resumes it with a Command.
"""

import logging
from datetime import date
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from tools.calendar_tools import (
    create_calendar_event,
)
from tools.calendar_tools import (
    find_free_time as find_free_time_tool,
)
from tools.notion_tools import (
    search_notion_tasks,
    update_notion_task,
)

logger = logging.getLogger(__name__)


class TaskWorkflowState(TypedDict):
    task_id: str
    task_title: str
    priority: str

    date: str
    duration_hours: int

    available_slots: list[dict]
    selected_slot: dict

    approved: bool | None

    calendar_event_id: str | None
    calendar_created: bool
    notion_updated: bool

    error: str | None


def _initial_state(date_str: str, duration_hours: int) -> TaskWorkflowState:
    return {
        "task_id": "",
        "task_title": "",
        "priority": "",
        "date": date_str,
        "duration_hours": duration_hours,
        "available_slots": [],
        "selected_slot": {},
        "approved": None,
        "calendar_event_id": None,
        "calendar_created": False,
        "notion_updated": False,
        "error": None,
    }


def find_task(state: TaskWorkflowState):
    """Find the highest-priority Notion task that is not started yet."""

    logger.info("Finding highest-priority task")

    try:
        tasks = search_notion_tasks.invoke({})
    except Exception as exc:
        logger.exception("Notion query failed")
        return {"error": f"Could not read Notion tasks: {exc}"}

    if not tasks:
        return {"error": "No active tasks found in Notion."}

    pending_tasks = [
        task
        for task in tasks
        if task.get("status", "").lower() == "not started"
    ]

    if not pending_tasks:
        return {
            "error": (
                "No tasks with status 'Not started' were found. "
                "Everything is already started or done."
            )
        }

    priority_order = {"high": 3, "medium": 2, "low": 1}

    def task_score(task):
        priority = priority_order.get(
            task.get("priority", "").lower(), 0
        )
        deadline = task.get("deadline")

        if deadline:
            try:
                deadline_value = date.fromisoformat(deadline)
            except ValueError:
                deadline_value = date.max
        else:
            deadline_value = date.max

        # Higher priority first; then earliest deadline first.
        return (priority, -deadline_value.toordinal())

    task = max(pending_tasks, key=task_score)

    logger.info(
        "Selected task %r (%s)", task.get("title"), task.get("priority")
    )

    return {
        "task_id": task["id"],
        "task_title": task["title"],
        "priority": task["priority"],
    }


def find_free_time(state: TaskWorkflowState):
    """Find available calendar slots on the target date."""

    logger.info(
        "Finding free time on %s for %s h",
        state["date"], state["duration_hours"],
    )

    try:
        slots = find_free_time_tool.invoke(
            {"date": state["date"], "duration_hours": state["duration_hours"]}
        )
    except Exception as exc:
        logger.exception("Calendar free-time lookup failed")
        return {"error": f"Could not read Google Calendar: {exc}"}

    if not slots:
        return {
            "available_slots": [],
            "error": (
                f"No free {state['duration_hours']}-hour slot was found "
                f"within working hours on {state['date']}."
            ),
        }

    return {"available_slots": slots}


def ask_for_approval(state: TaskWorkflowState):
    """Pause the workflow and request human approval."""

    logger.info("Pausing for user approval")

    approval = interrupt(
        {
            "message": "Approve scheduling this task?",
            "task_title": state["task_title"],
            "priority": state["priority"],
            "date": state["date"],
            "available_slots": state["available_slots"],
        }
    )

    return {
        "approved": bool(approval.get("approved")),
        "selected_slot": approval.get("selected_slot", {}),
    }


def create_event(state: TaskWorkflowState):
    """Create the Calendar event after approval."""

    if not state.get("approved"):
        return {}

    slot = state.get("selected_slot") or {}
    start, end = slot.get("start"), slot.get("end")

    if not start or not end:
        return {
            "calendar_created": False,
            "error": "Approval was missing a valid time slot.",
        }

    logger.info("Creating Calendar event %r at %s", state["task_title"], start)

    try:
        result = create_calendar_event.invoke(
            {
                "title": state["task_title"],
                "start_datetime": start,
                "end_datetime": end,
            }
        )
    except Exception as exc:
        logger.exception("Calendar event creation failed")
        return {
            "calendar_created": False,
            "error": f"Calendar event creation failed: {exc}",
        }

    logger.info("Created Calendar event %s", result.get("id"))

    return {
        "calendar_event_id": result["id"],
        "calendar_created": True,
    }


def update_task(state: TaskWorkflowState):
    """Update the Notion task after successful Calendar creation."""

    if not state.get("approved"):
        return {}

    if not state.get("calendar_created"):
        return {}

    logger.info("Marking Notion task %r as In progress", state["task_id"])

    try:
        update_notion_task.invoke(
            {"task_id": state["task_id"], "status": "In progress"}
        )
    except Exception as exc:
        logger.exception("Notion update failed")
        return {
            "notion_updated": False,
            "error": (
                "Calendar event was created, but updating the Notion "
                f"task failed: {exc}"
            ),
        }

    return {"notion_updated": True}


builder = StateGraph(TaskWorkflowState)

builder.add_node("find_task", find_task)
builder.add_node("find_free_time", find_free_time)
builder.add_node("ask_for_approval", ask_for_approval)
builder.add_node("create_event", create_event)
builder.add_node("update_task", update_task)


def _no_error(state: TaskWorkflowState) -> str:
    return "ok" if not state.get("error") else "error"


builder.add_edge(START, "find_task")
builder.add_conditional_edges(
    "find_task", _no_error, {"ok": "find_free_time", "error": END}
)
builder.add_conditional_edges(
    "find_free_time", _no_error, {"ok": "ask_for_approval", "error": END}
)
builder.add_edge("ask_for_approval", "create_event")
builder.add_edge("create_event", "update_task")
builder.add_edge("update_task", END)


checkpointer = MemorySaver()

workflow = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    # Manual smoke test: python -m agent.workflow
    import uuid
    from datetime import timedelta

    logging.basicConfig(level=logging.INFO)

    tomorrow = date.today() + timedelta(days=1)

    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex}"}}

    result = workflow.invoke(
        _initial_state(tomorrow.isoformat(), 2),
        config=config,
    )

    print("Workflow paused. Result:")
    print(result)
