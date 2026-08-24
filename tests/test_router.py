"""Tests for LLM-based intent classification and its safety fallbacks.

The Groq client is replaced with scripted fakes; no network is used.
"""

from types import SimpleNamespace

import agent.router as router_mod
from agent.router import ExtractedIntent, IntentDecision, classify_request


class _FakeExtractor:
    def __init__(self, result):
        self.result = result

    def invoke(self, messages):
        return self.result


class _FakeLLM:
    """Mimics ChatGroq().with_structured_output(schema)."""

    result = None
    fail = False

    def __init__(self, **kwargs):
        if _FakeLLM.fail:
            raise RuntimeError("groq down")

    def with_structured_output(self, schema):
        return _FakeExtractor(_FakeLLM.result)


def _patch_llm(monkeypatch, result=None, fail=False):
    _FakeLLM.result = result
    _FakeLLM.fail = fail
    monkeypatch.setattr(router_mod, "ChatGroq", _FakeLLM)


def test_empty_input_is_chat_without_llm(monkeypatch):
    def boom(**kwargs):
        raise AssertionError("LLM must not be called for empty input")

    monkeypatch.setattr(router_mod, "ChatGroq", boom)
    decision = classify_request("   ")
    assert decision.intent == "chat"


def test_missing_api_key_falls_back_to_chat(monkeypatch):
    monkeypatch.setattr(router_mod, "GROQ_API_KEY", "")
    decision = classify_request("schedule my top task tomorrow")
    assert decision.intent == "chat"


def test_llm_failure_falls_back_to_chat(monkeypatch):
    _patch_llm(monkeypatch, fail=True)
    decision = classify_request("book 2 hours tomorrow")
    assert decision.intent == "chat"
    assert decision.error is None


def test_scheduling_intent_extracted_and_kept(monkeypatch):
    result = ExtractedIntent(
        intent="schedule_task",
        date="2099-01-01",
        duration_hours=3,
    )
    _patch_llm(monkeypatch, result)

    decision = classify_request("block 3 hours on jan 1st")
    assert decision.intent == "schedule_task"
    assert decision.date == "2099-01-01"
    assert decision.duration_hours == 3
    assert decision.error is None


def test_missing_duration_gets_default(monkeypatch):
    from agent.config import DEFAULT_DURATION_HOURS

    result = ExtractedIntent(intent="schedule_task", date="2099-01-01")
    _patch_llm(monkeypatch, result)

    decision = classify_request("schedule something for jan 1st")
    assert decision.duration_hours == DEFAULT_DURATION_HOURS


def test_past_date_produces_error_not_workflow(monkeypatch):
    result = ExtractedIntent(
        intent="schedule_task",
        date="2020-01-01",
        duration_hours=2,
    )
    _patch_llm(monkeypatch, result)

    decision = classify_request("schedule it yesterday")
    assert decision.intent == "schedule_task"
    assert decision.error is not None
    assert "past" in decision.error


def test_garbage_date_produces_error(monkeypatch):
    result = ExtractedIntent(
        intent="schedule_task",
        date="not-a-date",
        duration_hours=2,
    )
    _patch_llm(monkeypatch, result)

    decision = classify_request("schedule it sometime")
    assert decision.error is not None


def test_chat_intent_passes_through_untouched(monkeypatch):
    result = ExtractedIntent(intent="chat")
    _patch_llm(monkeypatch, result)

    decision = classify_request("what are my overdue tasks?")
    assert decision.intent == "chat"
    assert decision.error is None


def test_validation_rejects_out_of_range_duration(monkeypatch):
    # Bypass pydantic bounds to simulate a misbehaving model.
    raw = SimpleNamespace(
        intent="schedule_task", date="2099-01-01", duration_hours=99
    )
    _patch_llm(monkeypatch, raw)

    decision = classify_request("book 99 hours")
    assert decision.intent == "schedule_task"
    assert decision.error is not None
    assert "Duration" in decision.error


def test_intent_decision_defaults():
    decision = IntentDecision(intent="chat")
    assert decision.date is None
    assert decision.duration_hours is None
    assert decision.error is None