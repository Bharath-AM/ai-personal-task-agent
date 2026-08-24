"""LangChain tools for the Notion task database.

API failures raise clean RuntimeErrors; the conversational agent converts
them into error tool-messages via ToolErrorMiddleware, while the
deterministic workflow catches them per node.

Validation happens before any write reaches Notion.
"""

import logging
from datetime import date

from langchain.tools import tool

from integrations.notion import (
    get_data_source_id,
    get_notion_client,
)

logger = logging.getLogger(__name__)

# Expected columns in the Notion database. If these don't match your
# database schema exactly, _extract_task raises a clear error.
REQUIRED_PROPERTIES = ("Title", "Status", "Priority", "Deadline")

VALID_PRIORITIES = ("High", "Medium", "Low")

# Safety cap so a misconfigured query can never loop forever.
MAX_PAGES = 5
PAGE_SIZE = 100


def _extract_task(page: dict) -> dict:
    """Convert a Notion page into our application's task format."""

    properties = page.get("properties")

    if not isinstance(properties, dict):
        raise RuntimeError(
            "Notion page has no 'properties' object; is this a task database?"
        )

    missing = [name for name in REQUIRED_PROPERTIES if name not in properties]
    if missing:
        raise RuntimeError(
            "Notion database is missing expected column(s): "
            + ", ".join(missing)
            + ". Expected columns: " + ", ".join(REQUIRED_PROPERTIES)
        )

    title_items = properties["Title"].get("title") or []
    title = "".join(item.get("plain_text", "") for item in title_items)

    status = (properties["Status"].get("status") or {}).get("name", "")
    priority = (properties["Priority"].get("select") or {}).get("name", "")
    deadline = (properties["Deadline"].get("date") or {}).get("start")

    return {
        "id": page["id"],
        "title": title,
        "status": status,
        "priority": priority,
        "deadline": deadline,
    }


def _query_all_tasks() -> list[dict]:
    """Query the task database, following pagination."""

    notion = get_notion_client()
    data_source_id = get_data_source_id()

    tasks: list[dict] = []
    cursor: str | None = None

    for _ in range(MAX_PAGES):
        kwargs = {"page_size": PAGE_SIZE}
        if cursor:
            kwargs["start_cursor"] = cursor

        response = notion.data_sources.query(
            data_source_id=data_source_id,
            **kwargs,
        )

        for page in response.get("results", []):
            tasks.append(_extract_task(page))

        cursor = response.get("next_cursor")
        if not response.get("has_more") or not cursor:
            break
    else:
        logger.warning(
            "Notion query stopped at MAX_PAGES=%s; results may be truncated",
            MAX_PAGES,
        )

    return tasks


def find_overdue_tasks(tasks: list[dict], today: date | None = None) -> list[dict]:
    """
    Return tasks whose deadline has passed and are not Done.

    Pure function; also used directly by tests and the workflow.
    """

    reference = today or date.today()
    overdue = []

    for task in tasks:
        status = (task.get("status") or "").lower()
        deadline = task.get("deadline")

        if status == "done":
            continue

        if not deadline:
            continue

        try:
            deadline_date = date.fromisoformat(deadline)
        except ValueError:
            logger.debug("Skipping task %r with malformed deadline %r",
                         task.get("title"), deadline)
            continue

        if deadline_date < reference:
            overdue.append(task)

    return overdue


@tool
def search_notion_tasks() -> list[dict]:
    """Search the Notion task database. Returns all tasks not marked Done."""

    tasks = _query_all_tasks()
    return [t for t in tasks if t["status"].lower() != "done"]


@tool
def get_overdue_tasks() -> list[dict]:
    """Get active tasks whose deadline has already passed."""

    tasks = _query_all_tasks()
    return find_overdue_tasks(tasks)


@tool
def get_notion_task(task_id: str) -> dict:
    """Get one Notion task by its page ID."""

    notion = get_notion_client()
    page = notion.pages.retrieve(page_id=task_id)
    return _extract_task(page)


@tool
def create_notion_task(title: str, priority: str, deadline: str) -> dict:
    """
    Create a new task in the Notion task database.

    Args:
        title: Short task name.
        priority: One of High, Medium, Low.
        deadline: Due date as YYYY-MM-DD.
    """

    if not title or not title.strip():
        return {"error": "Task title cannot be empty."}

    if priority not in VALID_PRIORITIES:
        return {
            "error": f"Priority must be one of {', '.join(VALID_PRIORITIES)}, "
                     f"got {priority!r}."
        }

    try:
        date.fromisoformat(deadline)
    except ValueError:
        return {"error": f"Deadline {deadline!r} must use YYYY-MM-DD format."}

    notion = get_notion_client()
    data_source_id = get_data_source_id()

    page = notion.pages.create(
        parent={
            "type": "data_source_id",
            "data_source_id": data_source_id,
        },
        properties={
            "Title": {
                "title": [{"text": {"content": title.strip()}}]
            },
            "Status": {"status": {"name": "Not started"}},
            "Priority": {"select": {"name": priority}},
            "Deadline": {"date": {"start": deadline}},
        },
    )

    return _extract_task(page)


@tool
def update_notion_task(
    task_id: str,
    status: str | None = None,
    priority: str | None = None,
    deadline: str | None = None,
) -> dict:
    """
    Update an existing Notion task. Only supplied fields are changed.

    Args:
        task_id: Notion page ID of the task.
        status: New status, e.g. "Not started", "In progress", "Done".
        priority: One of High, Medium, Low.
        deadline: New due date as YYYY-MM-DD.
    """

    properties: dict = {}

    if status is not None:
        properties["Status"] = {"status": {"name": status}}

    if priority is not None:
        if priority not in VALID_PRIORITIES:
            return {
                "error": f"Priority must be one of "
                         f"{', '.join(VALID_PRIORITIES)}, got {priority!r}."
            }
        properties["Priority"] = {"select": {"name": priority}}

    if deadline is not None:
        try:
            date.fromisoformat(deadline)
        except ValueError:
            return {"error": f"Deadline {deadline!r} must use YYYY-MM-DD format."}
        properties["Deadline"] = {"date": {"start": deadline}}

    if not properties:
        return {"error": "No properties were provided to update."}

    notion = get_notion_client()
    page = notion.pages.update(page_id=task_id, properties=properties)
    return _extract_task(page)


@tool
def complete_notion_task(task_id: str) -> dict:
    """Mark a Notion task as Done."""

    notion = get_notion_client()
    page = notion.pages.update(
        page_id=task_id,
        properties={"Status": {"status": {"name": "Done"}}},
    )
    return _extract_task(page)


@tool
def delete_notion_task(task_id: str) -> dict:
    """
    Delete (archive) a Notion task permanently.

    This is destructive. The application asks the user for confirmation
    before this tool runs.
    """

    notion = get_notion_client()
    page = notion.pages.update(page_id=task_id, archived=True)
    return {
        "id": page["id"],
        "deleted": bool(page.get("archived", True)),
    }