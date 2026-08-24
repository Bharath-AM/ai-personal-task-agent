"""Tests for calendar tools: free-slot computation and write guards.

The Google API wrapper is faked; no network is used.
"""

from datetime import datetime

import pytest

import tools.calendar_tools as ct
from tools.calendar_tools import (
    create_calendar_event,
    delete_calendar_event,
    find_free_time,
    get_calendar_events,
    update_calendar_event,
)

DATE = "2026-08-25"  # a Tuesday


def _event(start, end, title="Busy"):
    return {"id": "e1", "title": title, "start": start, "end": end}


def _patch_events(monkeypatch, events):
    calls = []

    def fake_get(date):
        calls.append(date)
        return events

    monkeypatch.setattr(ct, "api_get_calendar_events", fake_get)
    return calls


class TestFindFreeTime:
    def test_free_day_yields_back_to_back_slots(self, monkeypatch):
        _patch_events(monkeypatch, [])

        slots = find_free_time.invoke({"date": DATE, "duration_hours": 2})

        # 09:00-18:00 window -> 09,11,13,15 starts; 17+2h exceeds window.
        starts = [s["start"] for s in slots]
        assert starts == [
            f"{DATE}T09:00:00+05:30",
            f"{DATE}T11:00:00+05:30",
            f"{DATE}T13:00:00+05:30",
            f"{DATE}T15:00:00+05:30",
        ]
        assert slots[0]["end"] == f"{DATE}T11:00:00+05:30"

    def test_busy_block_is_avoided(self, monkeypatch):
        _patch_events(
            monkeypatch,
            [_event(f"{DATE}T10:00:00+05:30", f"{DATE}T12:00:00+05:30")],
        )

        slots = find_free_time.invoke({"date": DATE, "duration_hours": 2})

        starts = [datetime.fromisoformat(s["start"]).hour for s in slots]
        assert starts == [12, 14, 16]

    def test_all_day_events_are_ignored(self, monkeypatch):
        _patch_events(
            monkeypatch,
            [_event(DATE, DATE, title="Holiday (all day)")],
        )

        slots = find_free_time.invoke({"date": DATE, "duration_hours": 2})
        assert len(slots) == 4

    def test_malformed_times_are_skipped(self, monkeypatch):
        _patch_events(monkeypatch, [_event("garbage", "also-garbage")])

        slots = find_free_time.invoke({"date": DATE, "duration_hours": 2})
        assert len(slots) == 4

    def test_duration_longer_than_window_returns_empty(self, monkeypatch):
        _patch_events(monkeypatch, [])

        slots = find_free_time.invoke({"date": DATE, "duration_hours": 10})
        assert slots == []

    def test_zero_duration_returns_empty(self, monkeypatch):
        _patch_events(monkeypatch, [])
        assert find_free_time.invoke({"date": DATE, "duration_hours": 0}) == []

    def test_negative_duration_returns_empty(self, monkeypatch):
        _patch_events(monkeypatch, [])
        assert find_free_time.invoke({"date": DATE, "duration_hours": -3}) == []

    def test_non_integer_duration_raises(self, monkeypatch):
        _patch_events(monkeypatch, [])
        with pytest.raises(ValueError):
            find_free_time.invoke({"date": DATE, "duration_hours": 1.5})

    def test_full_day_busy_returns_empty(self, monkeypatch):
        _patch_events(
            monkeypatch,
            [
                _event(
                    f"{DATE}T00:00:00+05:30",
                    f"{DATE}T23:59:59+05:30",
                )
            ],
        )
        assert find_free_time.invoke({"date": DATE, "duration_hours": 1}) == []


class TestReadToolPassthrough:
    def test_get_calendar_events_passes_date_through(self, monkeypatch):
        calls = _patch_events(monkeypatch, [{"id": "x"}])
        result = get_calendar_events.invoke({"date": DATE})
        assert calls == [DATE]
        assert result == [{"id": "x"}]


class TestWriteGuards:
    def test_update_with_no_fields_is_rejected_without_api_call(
        self, monkeypatch
    ):
        def boom(**kwargs):
            raise AssertionError("API must not be called")

        monkeypatch.setattr(ct, "api_update_calendar_event", boom)

        result = update_calendar_event.invoke({"event_id": "e1"})
        assert "Nothing to update" in result["error"]

    def test_update_passes_only_given_fields(self, monkeypatch):
        received = {}

        def fake_update(event_id, title=None, start_datetime=None,
                        end_datetime=None):
            received.update(
                event_id=event_id, title=title,
                start_datetime=start_datetime, end_datetime=end_datetime,
            )
            return {"id": event_id}

        monkeypatch.setattr(ct, "api_update_calendar_event", fake_update)

        result = update_calendar_event.invoke(
            {"event_id": "e1", "title": "New name"}
        )

        assert result["id"] == "e1"
        assert received["title"] == "New name"
        assert received["start_datetime"] is None

    def test_delete_passthrough(self, monkeypatch):
        monkeypatch.setattr(
            ct, "api_delete_calendar_event",
            lambda event_id: {"id": event_id, "deleted": True},
        )
        result = delete_calendar_event.invoke({"event_id": "e9"})
        assert result == {"id": "e9", "deleted": True}

    def test_create_passthrough(self, monkeypatch):
        monkeypatch.setattr(
            ct,
            "api_create_calendar_event",
            lambda **kw: {"id": "new", **kw},
        )
        result = create_calendar_event.invoke(
            {
                "title": "Deep work",
                "start_datetime": f"{DATE}T09:00:00+05:30",
                "end_datetime": f"{DATE}T11:00:00+05:30",
            }
        )
        assert result["id"] == "new"
        assert result["title"] == "Deep work"