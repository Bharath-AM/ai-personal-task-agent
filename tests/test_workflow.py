"""End-to-end tests of the scheduling workflow graph.

External tools are replaced with scripted fakes inside the
agent.workflow namespace, then the real compiled graph is driven through
pause -> resume cycles. This verifies actual state transitions,
approval/rejection behavior, and error short-circuits.
"""

import agent.workflow as wf
from agent.workflow_runner import (
    get_interrupt_value,
    new_thread_id,
    resume_workflow,
    start_workflow,
    was_interrupted,
)

DATE = "2099-06-01"  # far future, always valid


class FakeTool:
    """Mimics a LangChain @tool object: .invoke(input)."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def invoke(self, input):
        self.calls.append(input)
        return self.fn(input)


def _task(id="t1", title="Write report", status="Not started",
          priority="High", deadline="2099-06-05"):
    return {
        "id": id, "title": title, "status": status,
        "priority": priority, "deadline": deadline,
    }


def _slot(start_h=9, end_h=11):
    return {
        "start": f"{DATE}T{start_h:02d}:00:00+05:30",
        "end": f"{DATE}T{end_h:02d}:00:00+05:30",
    }


class Fakes:
    def __init__(self, tasks=None, slots=None, notion_error=None,
                 calendar_error=None, create_error=None):
        self.search = FakeTool(
            lambda _inp: (_raise(notion_error) if notion_error else tasks)
        )
        self.free_time = FakeTool(
            lambda inp: (_raise(calendar_error) if calendar_error else slots)
        )
        self.create = FakeTool(
            lambda inp: (
                _raise(create_error)
                if create_error
                else {"id": "evt-1", **inp}
            )
        )
        self.update_notion = FakeTool(lambda inp: {"id": inp["task_id"]})

    def install(self, monkeypatch):
        monkeypatch.setattr(wf, "search_notion_tasks", self.search)
        monkeypatch.setattr(wf, "find_free_time_tool", self.free_time)
        monkeypatch.setattr(wf, "create_calendar_event", self.create)
        monkeypatch.setattr(wf, "update_notion_task", self.update_notion)


def _raise(message):
    raise RuntimeError(message)


def _fresh_thread():
    return new_thread_id("test")


def _start(monkeypatch, fakes, date=DATE, duration=2):
    fakes.install(monkeypatch)
    return start_workflow(thread_id=_fresh_thread(), date=date,
                          duration_hours=duration)


class TestHappyPath:
    def test_pauses_with_slot_choices_and_no_writes(self, monkeypatch):
        fakes = Fakes(tasks=[_task()], slots=[_slot(9, 11), _slot(13, 15)])
        result = _start(monkeypatch, fakes)

        assert was_interrupted(result) is True
        payload = get_interrupt_value(result)
        assert payload["task_title"] == "Write report"
        assert payload["priority"] == "High"
        assert len(payload["available_slots"]) == 2

        # Nothing may be written before approval.
        assert fakes.create.calls == []
        assert fakes.update_notion.calls == []
        assert result.get("approved") is None

    def test_approval_creates_event_and_updates_task(self, monkeypatch):
        fakes = Fakes(tasks=[_task()], slots=[_slot(9, 11)])
        fakes.install(monkeypatch)

        thread_id = _fresh_thread()
        start_workflow(thread_id=thread_id, date=DATE, duration_hours=2)

        final = resume_workflow(
            thread_id=thread_id, approved=True, selected_slot=_slot(13, 15)
        )

        assert final["calendar_created"] is True
        assert final["calendar_event_id"] == "evt-1"
        assert final["notion_updated"] is True
        assert final.get("error") is None

        # The user's chosen slot must be the one written to Calendar.
        create_input = fakes.create.calls[0]
        assert create_input["start_datetime"] == _slot(13, 15)["start"]
        assert create_input["end_datetime"] == _slot(13, 15)["end"]

        notion_kwargs = fakes.update_notion.calls[0]
        assert notion_kwargs == {"task_id": "t1", "status": "In progress"}

    def test_rejection_writes_nothing(self, monkeypatch):
        fakes = Fakes(tasks=[_task()], slots=[_slot()])
        fakes.install(monkeypatch)

        thread_id = _fresh_thread()
        start_workflow(thread_id=thread_id, date=DATE, duration_hours=2)

        final = resume_workflow(thread_id=thread_id, approved=False)

        assert final["approved"] is False
        assert final["calendar_created"] is False
        assert final["notion_updated"] is False
        assert fakes.create.calls == []
        assert fakes.update_notion.calls == []


class TestTaskSelection:
    def test_high_priority_beats_medium_even_with_later_deadline(
        self, monkeypatch
    ):
        tasks = [
            _task(id="m", title="Medium soon", priority="Medium",
                  deadline="2099-01-01"),
            _task(id="h", title="High later", priority="High",
                  deadline="2099-12-31"),
        ]
        fakes = Fakes(tasks=tasks, slots=[_slot()])
        result = _start(monkeypatch, fakes)

        assert get_interrupt_value(result)["task_title"] == "High later"

    def test_same_priority_earliest_deadline_wins(self, monkeypatch):
        tasks = [
            _task(id="a", title="Later", priority="High",
                  deadline="2099-12-31"),
            _task(id="b", title="Sooner", priority="High",
                  deadline="2099-02-02"),
        ]
        fakes = Fakes(tasks=tasks, slots=[_slot()])
        result = _start(monkeypatch, fakes)

        assert get_interrupt_value(result)["task_title"] == "Sooner"

    def test_malformed_deadline_treated_as_no_deadline(self, monkeypatch):
        tasks = [
            _task(id="x", title="Broken deadline", priority="Medium",
                  deadline="whenever"),
            _task(id="y", title="Real deadline", priority="Medium",
                  deadline="2099-03-03"),
        ]
        fakes = Fakes(tasks=tasks, slots=[_slot()])
        result = _start(monkeypatch, fakes)

        # Broken deadline sorts last within its priority tier.
        assert get_interrupt_value(result)["task_title"] == "Real deadline"

    def test_started_and_done_tasks_are_ignored(self, monkeypatch):
        tasks = [
            _task(id="d", title="Done thing", status="Done"),
            _task(id="p", title="In progress thing", status="In progress"),
            _task(id="n", title="The real one", status="Not started"),
        ]
        fakes = Fakes(tasks=tasks, slots=[_slot()])
        result = _start(monkeypatch, fakes)

        assert get_interrupt_value(result)["task_title"] == "The real one"


class TestErrorShortCircuits:
    def test_no_tasks_ends_without_calendar_call_or_pause(self, monkeypatch):
        fakes = Fakes(tasks=[], slots=[_slot()])
        result = _start(monkeypatch, fakes)

        assert was_interrupted(result) is False
        assert "No active tasks" in result["error"]
        # Conditional edge must prevent the Calendar API call.
        assert fakes.free_time.calls == []

    def test_no_pending_tasks_reports_clearly(self, monkeypatch):
        fakes = Fakes(tasks=[_task(status="In progress")], slots=[_slot()])
        result = _start(monkeypatch, fakes)

        assert was_interrupted(result) is False
        assert "Not started" in result["error"]

    def test_no_free_slots_ends_without_pause_or_writes(self, monkeypatch):
        fakes = Fakes(tasks=[_task()], slots=[])
        result = _start(monkeypatch, fakes)

        assert was_interrupted(result) is False
        assert "No free" in result["error"]
        assert fakes.create.calls == []

    def test_notion_api_failure_is_reported(self, monkeypatch):
        fakes = Fakes(notion_error="boom")
        result = _start(monkeypatch, fakes)

        assert was_interrupted(result) is False
        assert "Could not read Notion tasks" in result["error"]

    def test_calendar_read_failure_is_reported(self, monkeypatch):
        fakes = Fakes(tasks=[_task()], calendar_error="quota")
        result = _start(monkeypatch, fakes)

        assert was_interrupted(result) is False
        assert "Could not read Google Calendar" in result["error"]

    def test_create_failure_after_approval_sets_error_not_silent(
        self, monkeypatch
    ):
        fakes = Fakes(tasks=[_task()], slots=[_slot()],
                      create_error="insert failed")
        fakes.install(monkeypatch)

        thread_id = _fresh_thread()
        start_workflow(thread_id=thread_id, date=DATE, duration_hours=2)

        final = resume_workflow(
            thread_id=thread_id, approved=True, selected_slot=_slot()
        )

        assert final["calendar_created"] is False
        assert "Calendar event creation failed" in final["error"]
        # Notion must not be touched when the event creation failed.
        assert fakes.update_notion.calls == []


class TestThreadIsolation:
    def test_two_threads_do_not_share_state(self, monkeypatch):
        fakes = Fakes(tasks=[_task()], slots=[_slot()])
        fakes.install(monkeypatch)

        thread_a = _fresh_thread()
        thread_b = _fresh_thread()
        assert thread_a != thread_b

        start_workflow(thread_id=thread_a, date=DATE, duration_hours=2)
        start_workflow(thread_id=thread_b, date=DATE, duration_hours=2)

        final_b = resume_workflow(
            thread_id=thread_b, approved=True, selected_slot=_slot()
        )
        assert final_b["calendar_created"] is True

        # Thread A must still be paused and untouched.
        assert fakes.create.calls == [
            {
                "title": "Write report",
                "start_datetime": _slot()["start"],
                "end_datetime": _slot()["end"],
            }
        ]


def test_new_thread_ids_are_unique():
    ids = {new_thread_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(i.startswith("wf-") for i in ids)


def test_interrupt_helpers_on_synthetic_results():
    fake_interrupt = type("I", (), {"value": {"x": 1}})()
    assert was_interrupted({"__interrupt__": [fake_interrupt]}) is True
    assert get_interrupt_value({"__interrupt__": [fake_interrupt]}) == {"x": 1}
    assert was_interrupted({}) is False
    assert get_interrupt_value({}) is None


def test_uuid_uniqueness():
    import uuid as uuid_mod

    assert len({uuid_mod.uuid4().hex for _ in range(50)}) == 50