"""Tests for the conversational agent module.

Includes a real end-to-end human-in-the-loop test: a scripted fake LLM
requests a destructive tool, the graph must pause, and only after an
'approve' resume does the write actually happen.
"""

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import tools.notion_tools as nt
from agent.agent import (
    APPROVAL_REQUIRED_TOOLS,
    TOOLS,
    get_agent,
)


class TestAgentComposition:
    def test_get_agent_is_cached_per_process(self):
        assert get_agent() is get_agent()

    def test_tool_surface(self):
        names = {t.name for t in TOOLS}

        expected = {
            "search_notion_tasks",
            "get_notion_task",
            "get_overdue_tasks",
            "create_notion_task",
            "update_notion_task",
            "complete_notion_task",
            "delete_notion_task",
            "get_calendar_events",
            "find_free_time",
            "update_calendar_event",
            "delete_calendar_event",
        }
        assert expected == names

        # Event creation is workflow-only and must never be an agent tool.
        assert "create_calendar_event" not in names

    def test_destructive_tools_are_registered_for_approval(self):
        names = {t.name for t in TOOLS}
        assert set(APPROVAL_REQUIRED_TOOLS) <= names


class ScriptedChatModel(BaseChatModel):
    """Returns queued responses; supports bind_tools like real models."""

    responses: list

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self):
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        message = self.responses.pop(0)
        return ChatResult(generations=[ChatGeneration(message=message)])


def _build_hitl_agent():
    return create_agent(
        model=ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "delete_notion_task",
                            "args": {"task_id": "page-1"},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="The task has been deleted."),
            ]
        ),
        tools=[nt.delete_notion_task],
        system_prompt="test",
        checkpointer=MemorySaver(),
        middleware=[
            HumanInTheLoopMiddleware(interrupt_on={"delete_notion_task": True})
        ],
    )


class TestHumanInTheLoopApproval:
    def _patch_delete(self, monkeypatch, record):
        class FakePages:
            def update(self, **kwargs):
                record.append(kwargs)
                return {
                    "id": kwargs["page_id"],
                    "archived": kwargs.get("archived", False),
                }

        client = type("C", (), {"pages": FakePages()})()
        monkeypatch.setattr(nt, "get_notion_client", lambda: client)

    def test_delete_pauses_and_requires_approval_before_write(
        self, monkeypatch
    ):
        record = []
        self._patch_delete(monkeypatch, record)

        agent = _build_hitl_agent()
        config = {"configurable": {"thread_id": "hitl-approve"}}

        result = agent.invoke(
            {"messages": [HumanMessage(content="delete my old task")]},
            config=config,
        )

        # Graph paused; nothing deleted yet.
        assert result.get("__interrupt__")
        requests = result["__interrupt__"][0].value["action_requests"]
        assert requests[0]["name"] == "delete_notion_task"
        assert requests[0]["args"] == {"task_id": "page-1"}
        assert record == []

    def test_approval_executes_the_write_and_finishes(self, monkeypatch):
        record = []
        self._patch_delete(monkeypatch, record)

        agent = _build_hitl_agent()
        config = {"configurable": {"thread_id": "hitl-run"}}

        agent.invoke(
            {"messages": [HumanMessage(content="delete my old task")]},
            config=config,
        )

        final = agent.invoke(
            Command(resume={"decisions": [{"type": "approve"}]}),
            config=config,
        )

        assert record == [{"page_id": "page-1", "archived": True}]
        assert final["messages"][-1].content == "The task has been deleted."

    def test_rejection_never_touches_external_state(self, monkeypatch):
        record = []
        self._patch_delete(monkeypatch, record)

        agent = _build_hitl_agent()
        config = {"configurable": {"thread_id": "hitl-reject"}}

        agent.invoke(
            {"messages": [HumanMessage(content="delete my old task")]},
            config=config,
        )

        final = agent.invoke(
            Command(
                resume={
                    "decisions": [
                        {"type": "reject", "message": "user said no"}
                    ]
                }
            ),
            config=config,
        )

        assert record == []
        assert final["messages"][-1].content  # model acknowledged rejection


# =====================================================================
# ToolMessage serialization contract (regression for Groq HTTP 400
# "'role:tool' content must be a string or non-empty list").
#
# Root cause: tools returning Python lists/dicts put those objects
# verbatim into ToolMessage.content; an empty calendar day ([] ) is an
# invalid empty-list content for Groq. The agent therefore binds JSON
# wrappers (_as_json_tool); these tests enforce the contract.
# =====================================================================

import json as json_mod

import pytest
from langchain.agents.middleware import ToolErrorMiddleware
from langchain_core.tools import StructuredTool
from pydantic import Field

from agent.agent import (
    AGENT_TOOLS,
    _as_json_tool,
    _surface_tool_error,
)


class RecordingChatModel(BaseChatModel):
    """Scripted responses + records every inbound message list."""

    responses: list
    received: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self):
        return "recording"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        message = self.responses.pop(0)
        return ChatResult(generations=[ChatGeneration(message=message)])


class TestJsonWrappers:
    def test_agent_tools_cover_same_surface(self):
        assert {t.name for t in AGENT_TOOLS} == {t.name for t in TOOLS}
        for wrapped, original in zip(AGENT_TOOLS, TOOLS):
            assert wrapped.args_schema == original.args_schema

    @staticmethod
    def _probe(payload):
        def probe():
            return payload

        return StructuredTool.from_function(
            func=probe,
            name="payload_probe",
            description="probe",
        )

    @pytest.mark.parametrize(
        "payload",
        [
            [],  # empty calendar day
            {},
            [{"id": "e1", "start": "2026-08-24"}],
            {"nested": {"when": "2026-08-24T09:00:00+05:30"}},
        ],
    )
    def test_wrapped_tool_always_returns_json_string(self, payload):
        result = _as_json_tool(self._probe(payload)).invoke({})
        assert isinstance(result, str)
        assert json_mod.loads(result) == json_mod.loads(
            json_mod.dumps(payload, default=str)
        )

    def test_datetime_payloads_are_serializable(self):
        from datetime import UTC, datetime

        result = _as_json_tool(
            self._probe({"at": datetime(2026, 8, 24, 9, 0, tzinfo=UTC)})
        ).invoke({})
        assert isinstance(result, str)
        assert "2026" in result


class TestGroqToolMessageContract:
    """Every role:tool message reaching the model must serialize safely."""

    def _run_turn_with_payload(self, payload):
        probe = StructuredTool.from_function(
            func=lambda **kw: payload,
            name="payload_probe",
            description="returns a payload",
        )
        wrapped = _as_json_tool(probe)

        model = RecordingChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "payload_probe",
                            "args": {},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="ok"),
            ]
        )
        model.received = []  # reset mutable class attr per test

        agent = create_agent(
            model=model,
            tools=[wrapped],
            system_prompt="test",
            checkpointer=MemorySaver(),
        )
        agent.invoke(
            {"messages": [HumanMessage(content="go")]},
            config={"configurable": {"thread_id": "contract"}},
        )

        tool_messages = [
            m for batch in model.received for m in batch if m.type == "tool"
        ]
        assert tool_messages, "model never received a tool result"

        for message in tool_messages:
            assert isinstance(message.content, str), (
                f"content was {type(message.content)}"
            )
            assert message.content.strip() != ""

    def test_empty_list_result_is_valid_string(self):
        self._run_turn_with_payload([])

    def test_list_of_dicts_result_is_valid_string(self):
        self._run_turn_with_payload([{"id": "e1"}, {"id": "e2"}])

    def test_dict_result_is_valid_string(self):
        self._run_turn_with_payload({"key": "value", "n": 3})

    def test_tool_error_becomes_string_content_not_crash(self):
        def boom(**kwargs):
            raise RuntimeError("Calendar item x was not found.")

        probe = StructuredTool.from_function(
            func=boom,
            name="boom_probe",
            description="always fails",
        )
        wrapped = _as_json_tool(probe)

        model = RecordingChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "boom_probe",
                            "args": {},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="explained the failure"),
            ]
        )
        model.received = []

        agent = create_agent(
            model=model,
            tools=[wrapped],
            system_prompt="test",
            checkpointer=MemorySaver(),
            middleware=[ToolErrorMiddleware(on_error=_surface_tool_error)],
        )

        final = agent.invoke(
            {"messages": [HumanMessage(content="go")]},
            config={"configurable": {"thread_id": "contract-err"}},
        )

        tool_messages = [
            m for batch in model.received for m in batch if m.type == "tool"
        ]
        assert tool_messages
        for message in tool_messages:
            assert isinstance(message.content, str)
            assert "Tool failed" in message.content
        assert final["messages"][-1].content == "explained the failure"