"""Google Calendar API wrapper.

The authenticated service is built once and reused; google-auth refreshes
expired access tokens transparently on subsequent requests.

Google API failures are translated into RuntimeErrors with actionable
messages so callers (workflow nodes, ToolErrorMiddleware) can surface
them gracefully instead of leaking raw googleapiclient exceptions.
"""

import logging
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from agent.config import TIMEZONE, TIMEZONE_NAME
from auth.google_auth import get_google_credentials

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_calendar_service():
    """Create (once) an authenticated Google Calendar service."""

    credentials = get_google_credentials()
    return build("calendar", "v3", credentials=credentials)


@contextmanager
def google_api_call(event_id: str | None = None):
    """Translate Google HttpErrors into clean, actionable RuntimeErrors."""

    try:
        yield
    except HttpError as exc:
        status = getattr(exc.resp, "status", None)
        if status == 404:
            raise RuntimeError(
                f"Calendar item {event_id or ''} was not found. "
                "It may have been deleted already."
            ) from exc
        if status in (401, 403):
            raise RuntimeError(
                f"Google Calendar rejected the request ({status}). Your "
                "saved sign-in may be stale - delete token.json and re-run "
                "the app locally to authenticate again."
            ) from exc
        raise RuntimeError(
            f"Google Calendar API error (HTTP {status}): {exc}"
        ) from exc



def _day_bounds(date_str: str) -> tuple[str, str]:
    """Return RFC3339 timeMin/timeMax for a local calendar day."""

    day = datetime.strptime(date_str, "%Y-%m-%d").date()

    start = datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=TIMEZONE)
    end = datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=TIMEZONE)

    return start.isoformat(), end.isoformat()


def get_calendar_events(date: str) -> list[dict]:
    """
    Get calendar events for a date.

    Args:
        date: YYYY-MM-DD.
    """

    service = get_calendar_service()
    time_min, time_max = _day_bounds(date)

    try:
        response = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=time_min,
                timeMax=time_max,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
    except HttpError as exc:
        raise RuntimeError(
            f"Could not read Google Calendar events for {date}: {exc}"
        ) from exc

    events = []

    for event in response.get("items", []):
        start = event.get("start", {})
        end = event.get("end", {})

        events.append(
            {
                "id": event.get("id"),
                "title": event.get("summary", "Untitled event"),
                "start": start.get("dateTime", start.get("date")),
                "end": end.get("dateTime", end.get("date")),
            }
        )

    return events


def create_calendar_event(
    title: str,
    start_datetime: str,
    end_datetime: str,
) -> dict:
    """Create a Google Calendar event."""

    service = get_calendar_service()

    event = {
        "summary": title,
        "start": {"dateTime": start_datetime, "timeZone": TIMEZONE_NAME},
        "end": {"dateTime": end_datetime, "timeZone": TIMEZONE_NAME},
    }

    with google_api_call(None):
        created = (
            service.events()
            .insert(calendarId="primary", body=event)
            .execute()
        )

    return {
        "id": created["id"],
        "title": created.get("summary", title),
        "start": created["start"].get("dateTime"),
        "end": created["end"].get("dateTime"),
        "html_link": created.get("htmlLink"),
    }


def update_calendar_event(
    event_id: str,
    title: str | None = None,
    start_datetime: str | None = None,
    end_datetime: str | None = None,
) -> dict:
    """Update an existing Google Calendar event."""

    service = get_calendar_service()

    with google_api_call(event_id):
        event = (
            service.events()
            .get(calendarId="primary", eventId=event_id)
            .execute()
        )

    if title is not None:
        event["summary"] = title

    if start_datetime is not None:
        event["start"] = {
            "dateTime": start_datetime,
            "timeZone": TIMEZONE_NAME,
        }

    if end_datetime is not None:
        event["end"] = {
            "dateTime": end_datetime,
            "timeZone": TIMEZONE_NAME,
        }

    with google_api_call(event_id):
        updated = (
            service.events()
            .update(calendarId="primary", eventId=event_id, body=event)
            .execute()
        )

    return {
        "id": updated["id"],
        "title": updated.get("summary"),
        "start": updated["start"].get("dateTime"),
        "end": updated["end"].get("dateTime"),
    }


def delete_calendar_event(event_id: str) -> dict:
    """Delete (cancel) a Google Calendar event."""

    service = get_calendar_service()
    with google_api_call(event_id):
        service.events().delete(
            calendarId="primary",
            eventId=event_id,
        ).execute()

    return {"id": event_id, "deleted": True}