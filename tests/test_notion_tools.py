"""Tests for Notion tools: extraction, pagination, validation, writes.

The Notion client is faked; no network is used.
"""

from datetime import date, timedelta
from types import SimpleNamespace

import pytest

import tools.notion_tools as nt
from tools.notion_tools import (
    _extract_task,
    complete_notion_task,
    create_notion_task,
    delete_notion_task,
    find_overdue_tasks,
    search_notion_tasks,
    update_notion_task,
)


def _page(title="Task A", status="Not started", priority="High",
          deadline="2026-09-01", page_id="page-1"):
    return {
        "id": page_id,
        "properties": {
            "Title": {"title": [{"plain_text": title}]},
            "Status": {"status": {"name": status}},
            "Priority": {"select": {"name": priority}},
            "Deadline": {"date": None if deadline is None
                         else {"start": deadline}},
        },
    }


def _task(id="t1", title="Task A", status="Not started",
          priority="High", deadline="2026-08-20"):
    """A task in application format (output of _extract_task)."""
    return {
        "id": id, "title": title, "status": status,
        "priority": priority, "deadline": deadline,
    }


class TestExtractTask:
    def test_full_mapping(self):
        task = _extract_task(_page())
        assert task == {
            "id": "page-1",
            "title": "Task A",
            "status": "Not started",
            "priority": "High",
            "deadline": "2026-09-01",
        }

    def test_empty_fields(self):
        page = _page(title="", status="", priority="", deadline=None)
        task = _extract_task(page)
        assert task["title"] == ""
        assert task["status"] == ""
        assert task["priority"] == ""
        assert task["deadline"] is None

    def test_missing_column_raises_clear_error(self):
        page = _page()
        del page["properties"]["Priority"]
        with pytest.raises(RuntimeError) as excinfo:
            _extract_task(page)
        assert "Priority" in str(excinfo.value)

    def test_no_properties_raises(self):
        with pytest.raises(RuntimeError):
            _extract_task({"id": "x"})


class TestFindOverdueTasks:
    TODAY = date(2026, 8, 24)

    def test_overdue_detected(self):
        overdue = find_overdue_tasks([_task()], today=self.TODAY)
        assert len(overdue) == 1
        assert overdue[0]["id"] == "t1"

    def test_deadline_today_is_not_overdue(self):
        tasks = [_task(deadline=self.TODAY.isoformat())]
        assert find_overdue_tasks(tasks, today=self.TODAY) == []

    def test_done_tasks_skipped_even_if_late(self):
        tasks = [_task(status="Done", deadline="2020-01-01")]
        assert find_overdue_tasks(tasks, today=self.TODAY) == []

    def test_missing_deadline_skipped(self):
        tasks = [_task(deadline=None)]
        assert find_overdue_tasks(tasks, today=self.TODAY) == []

    def test_malformed_deadline_skipped(self):
        tasks = [_task(deadline="next friday")]
        assert find_overdue_tasks(tasks, today=self.TODAY) == []

    def test_future_deadline_not_overdue(self):
        future = (self.TODAY + timedelta(days=3)).isoformat()
        tasks = [_task(deadline=future)]
        assert find_overdue_tasks(tasks, today=self.TODAY) == []


class FakeNotionQuery:
    """Fake notion.data_sources.query supporting pagination."""

    def __init__(self, pages):
        # pages: list of response dicts returned on successive calls
        self.pages = list(pages)
        self.calls = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return self.pages.pop(0)


def _patch_query(monkeypatch, fake_query):
    monkeypatch.setattr(
        nt, "get_notion_client", lambda: SimpleClient(fake_query)
    )
    monkeypatch.setattr(nt, "get_data_source_id", lambda: "db-123")


class SimpleClient:
    def __init__(self, fake_query):
        self.data_sources = SimpleNamespace(query=fake_query.query)


class TestSearchTasks:
    def test_filters_done_and_follows_pagination(self, monkeypatch):
        first = {
            "results": [
                _page(page_id="1", status="Not started"),
                _page(page_id="2", status="Done"),
            ],
            "has_more": True,
            "next_cursor": "cursor-2",
        }
        second = {
            "results": [_page(page_id="3", status="In progress")],
            "has_more": False,
            "next_cursor": None,
        }
        fake = FakeNotionQuery([first, second])
        _patch_query(monkeypatch, fake)

        tasks = search_notion_tasks.invoke({})

        assert [t["id"] for t in tasks] == ["1", "3"]
        assert len(fake.calls) == 2
        assert fake.calls[0].get("start_cursor") is None
        assert fake.calls[1]["start_cursor"] == "cursor-2"
        assert fake.calls[1]["page_size"] == nt.PAGE_SIZE

    def test_stops_at_max_pages(self, monkeypatch):
        endless = [
            {
                "results": [_page(page_id=str(i))],
                "has_more": True,
                "next_cursor": f"c{i}",
            }
            for i in range(nt.MAX_PAGES + 3)
        ]
        fake = FakeNotionQuery(endless)
        _patch_query(monkeypatch, fake)

        search_notion_tasks.invoke({})
        assert len(fake.calls) == nt.MAX_PAGES


def _patch_pages(monkeypatch, record):
    class FakePages:
        def create(self, **kwargs):
            record.append(("create", kwargs))
            return _page()

        def update(self, **kwargs):
            record.append(("update", kwargs))
            return _page()

    client = SimpleNamespace(pages=FakePages(), data_sources=None)
    monkeypatch.setattr(nt, "get_notion_client", lambda: client)
    monkeypatch.setattr(nt, "get_data_source_id", lambda: "db-123")


class TestCreateTaskValidation:
    def test_invalid_priority_never_calls_api(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = create_notion_task.invoke(
            {"title": "X", "priority": "Urgent", "deadline": "2026-09-01"}
        )

        assert result == {"error": result.get("error")}
        assert "Priority must be" in result["error"]
        assert record == []

    def test_bad_deadline_format_rejected(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = create_notion_task.invoke(
            {"title": "X", "priority": "High", "deadline": "tomorrow"}
        )
        assert "YYYY-MM-DD" in result["error"]
        assert record == []

    def test_blank_title_rejected(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = create_notion_task.invoke(
            {"title": "   ", "priority": "High", "deadline": "2026-09-01"}
        )
        assert "empty" in result["error"]
        assert record == []

    def test_valid_create_sends_expected_properties(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = create_notion_task.invoke(
            {"title": "Write report", "priority": "Medium",
             "deadline": "2026-09-01"}
        )

        assert result["title"] == "Task A"  # from fake page response
        kind, kwargs = record[0]
        assert kind == "create"
        props = kwargs["properties"]
        assert props["Status"] == {"status": {"name": "Not started"}}
        assert props["Priority"] == {"select": {"name": "Medium"}}
        assert props["Deadline"] == {"date": {"start": "2026-09-01"}}


class TestUpdateTaskValidation:
    def test_no_fields_is_error(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = update_notion_task.invoke({"task_id": "p1"})
        assert "No properties" in result["error"]
        assert record == []

    def test_invalid_priority_rejected(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = update_notion_task.invoke(
            {"task_id": "p1", "priority": "urgent"}
        )
        assert "Priority must be" in result["error"]
        assert record == []

    def test_invalid_deadline_rejected(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = update_notion_task.invoke(
            {"task_id": "p1", "deadline": "31/12/2026"}
        )
        assert "YYYY-MM-DD" in result["error"]
        assert record == []

    def test_status_update_builds_partial_properties(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        update_notion_task.invoke(
            {"task_id": "p1", "status": "In progress"}
        )

        _, kwargs = record[0]
        assert kwargs["page_id"] == "p1"
        assert kwargs["properties"] == {
            "Status": {"status": {"name": "In progress"}}
        }


class TestCompleteAndDelete:
    def test_complete_sets_done(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        complete_notion_task.invoke({"task_id": "p1"})

        _, kwargs = record[0]
        assert kwargs["properties"] == {
            "Status": {"status": {"name": "Done"}}
        }

    def test_delete_archives(self, monkeypatch):
        record = []
        _patch_pages(monkeypatch, record)

        result = delete_notion_task.invoke({"task_id": "p1"})

        kind, kwargs = record[0]
        assert kind == "update"
        assert kwargs["archived"] is True
        assert result["deleted"] is True