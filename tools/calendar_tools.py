"""LangChain tools for Google Calendar.

Read tools are freely available to the agent. Write tools
(create/update/delete) exist so the deterministic workflow and the
approval-gated chat path can use them; the conversational agent only
gets update/delete, and those run behind human-in-the-loop approval.
"""

import logging
from datetime import datetime, timedelta

from langchain.tools import tool

from agent.config import TIMEZONE, WORK_END_HOUR, WORK_START_HOUR
from integrations.google_calendar import (
    create_calendar_event as api_create_calendar_event,
)
from integrations.google_calendar import (
    delete_calendar_event as api_delete_calendar_event,
)
from integrations.google_calendar import (
    get_calendar_events as api_get_calendar_events,
)
from integrations.google_calendar import (
    update_calendar_event as api_update_calendar_event,
)

logger = logging.getLogger(__name__)


@tool
def get_calendar_events(date: str) -> list[dict]:
    """
    Get Google Calendar events for a date.

    Args:
        date: Date in YYYY-MM-DD format.
    """

    return api_get_calendar_events(date)


@tool
def find_free_time(date: str, duration_hours: int) -> list[dict]:
    """
    Find available calendar slots on a date.

    Working hours are configurable (default 09:00-18:00 local time).
    Returns non-overlapping candidate slots of the requested duration.

    Args:
        date: Date in YYYY-MM-DD format.
        duration_hours: Required slot length in whole hours.
    """

    if not isinstance(duration_hours, int) or isinstance(duration_hours, bool):
        raise ValueError(f"duration_hours must be an integer, got {duration_hours!r}")

    if duration_hours <= 0:
        return []

    events = api_get_calendar_events(date)

    busy_periods = []

    for event in events:
        start = event.get("start")
        end = event.get("end")

        # Skip all-day events (they have date strings without a time part).
        if not start or "T" not in str(start):
            continue

        try:
            # Python 3.11+ fromisoformat parses trailing "Z" directly.
            start_dt = datetime.fromisoformat(str(start))
            end_dt = datetime.fromisoformat(str(end))
        except ValueError:
            logger.debug("Skipping event with unparseable times: %r", event)
            continue

        busy_periods.append((start_dt, end_dt))

    day_start = datetime.fromisoformat(
        f"{date}T{WORK_START_HOUR:02d}:00:00"
    ).replace(tzinfo=TIMEZONE)

    day_end = datetime.fromisoformat(
        f"{date}T{WORK_END_HOUR:02d}:00:00"
    ).replace(tzinfo=TIMEZONE)

    duration = timedelta(hours=duration_hours)

    slots = []
    current = day_start

    while current + duration <= day_end:
        slot_end = current + duration

        overlaps = any(
            current < busy_end and slot_end > busy_start
            for busy_start, busy_end in busy_periods
        )

        if not overlaps:
            slots.append(
                {"start": current.isoformat(), "end": slot_end.isoformat()}
            )
            # Jump past this candidate so suggestions never overlap.
            current = slot_end
        else:
            current += timedelta(minutes=30)

    return slots


@tool
def create_calendar_event(
    title: str,
    start_datetime: str,
    end_datetime: str,
) -> dict:
    """
    Create a Google Calendar event. Performs an external write action.

    In the chat path this tool is NOT given to the model directly;
    creation goes through the scheduling workflow with user approval.

    Args:
        title: Event title.
        start_datetime: ISO datetime with offset.
        end_datetime: ISO datetime with offset.
    """

    return api_create_calendar_event(
        title=title,
        start_datetime=start_datetime,
        end_datetime=end_datetime,
    )


@tool
def update_calendar_event(
    event_id: str,
    title: str | None = None,
    start_datetime: str | None = None,
    end_datetime: str | None = None,
) -> dict:
    """
    Update an existing Google Calendar event. Destructive-ish external
    write; requires human approval before it runs.

    Args:
        event_id: Google Calendar event ID.
        title: New title, or null to keep.
        start_datetime: New ISO start datetime, or null to keep.
        end_datetime: New ISO end datetime, or null to keep.
    """

    if title is None and start_datetime is None and end_datetime is None:
        return {"error": "Nothing to update: provide title and/or new times."}

    return api_update_calendar_event(
        event_id=event_id,
        title=title,
        start_datetime=start_datetime,
        end_datetime=end_datetime,
    )


@tool
def delete_calendar_event(event_id: str) -> dict:
    """
    Delete (cancel) a Google Calendar event. Destructive external write;
    requires human approval before it runs.

    Args:
        event_id: Google Calendar event ID.
    """

    return api_delete_calendar_event(event_id)