"""Streamlit UI for the AI Personal Task Agent.

Two paths behind one chat box:

1. Conversational agent (LangChain): reads tasks/events, manages Notion
   tasks, and can update/delete calendar events or delete Notion tasks --
   destructive tools pause the agent until the user approves them here.

2. Scheduling workflow (LangGraph): books the highest-priority Notion task
   into a free Calendar slot. Always pauses for explicit slot approval;
   nothing is written to Google Calendar without it.

Chat UX: the user's message renders immediately, the assistant reply
streams token-by-token using LangGraph's native message streaming
(stream_mode="messages"), tool activity is shown in a status panel, and
interrupts/approval cards take over exactly as before.
"""

import json
import logging

import streamlit as st
from langchain_core.messages import AIMessageChunk, ToolMessage
from langgraph.types import Command

from agent.agent import get_agent
from agent.config import (
    GOOGLE_TOKEN_PATH,
    NOTION_DATABASE_ID,
    NOTION_TOKEN,
    setup_logging,
)
from agent.router import classify_request
from agent.workflow_runner import (
    get_interrupt_value,
    new_thread_id,
    resume_workflow,
    start_workflow,
    was_interrupted,
)

setup_logging()
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="AI Personal Task Agent",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 AI Personal Task Agent")
st.caption("Manage Notion tasks and Google Calendar with natural language.")

# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent_thread_id" not in st.session_state:
    # One conversation thread per browser session; the checkpointer keeps
    # tool context across turns. A fresh page load starts fresh memory.
    st.session_state.agent_thread_id = new_thread_id("chat")

# Describes a paused graph waiting for user input:
#   {"kind": "scheduling", ...} or {"kind": "agent_action", ...}
if "pending" not in st.session_state:
    st.session_state.pending = None


def _content_text(message) -> str:
    """Extract plain text from a LangChain message."""

    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _add_assistant_message(text: str) -> None:
    st.session_state.messages.append({"role": "assistant", "content": text})


def _agent_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.agent_thread_id}}


# ---------------------------------------------------------
# Sidebar - real connection status (no network calls)
# ---------------------------------------------------------

st.sidebar.header("Connections")

if NOTION_TOKEN and NOTION_DATABASE_ID:
    st.sidebar.success("Notion configured")
else:
    st.sidebar.error(
        "Notion not configured (set NOTION_TOKEN and "
        "NOTION_DATABASE_ID in .env)"
    )

if GOOGLE_TOKEN_PATH.exists():
    st.sidebar.success("Google Calendar signed in")
else:
    st.sidebar.warning(
        "Google Calendar not signed in yet "
        "(run the app locally once to authenticate)"
    )

# ---------------------------------------------------------
# Chat history
# ---------------------------------------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------------
# Pending approvals (paused graphs)
# ---------------------------------------------------------


def _render_scheduling_approval(pending: dict) -> None:
    """Slot-selection approval card for the scheduling workflow."""

    result = pending.get("result") or {}
    interrupt_value = pending.get("interrupt_value") or {}

    task_title = interrupt_value.get("task_title") or result.get(
        "task_title", "Unknown task"
    )
    priority = interrupt_value.get("priority") or result.get("priority", "?")
    date = interrupt_value.get("date") or result.get("date", "?")
    slots = interrupt_value.get("available_slots") or []

    st.divider()
    st.subheader("📅 Scheduling approval")
    st.write(f"**Task:** {task_title}")
    st.write(f"**Priority:** {priority}")
    st.write(f"**Date:** {date}")

    if not slots:
        st.warning("No suitable free slots were found.")
        if st.button("Close", use_container_width=True):
            st.session_state.pending = None
            st.rerun()
        return

    st.write("**Available slots:**")
    for index, slot in enumerate(slots):
        st.write(f"{index + 1}. {slot['start']} → {slot['end']}")

    selected_index = st.selectbox(
        "Choose a slot",
        options=range(len(slots)),
        format_func=lambda i: f"{slots[i]['start']} → {slots[i]['end']}",
    )
    selected_slot = slots[selected_index]

    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Approve", type="primary", use_container_width=True):
            try:
                final = resume_workflow(
                    thread_id=pending["thread_id"],
                    approved=True,
                    selected_slot=selected_slot,
                )

                st.session_state.pending = None

                if final.get("error"):
                    _add_assistant_message(f"⚠️ {final['error']}")
                else:
                    _add_assistant_message(
                        f"✅ Scheduled **{task_title}** on **{date}** from "
                        f"**{selected_slot['start']}** to "
                        f"**{selected_slot['end']}**."
                    )
                st.rerun()
            except Exception as exc:
                logger.exception("Failed to schedule task")
                st.error(f"Failed to schedule task: {exc}")

    with col2:
        if st.button("❌ Cancel", use_container_width=True):
            try:
                resume_workflow(
                    thread_id=pending["thread_id"],
                    approved=False,
                )
                st.session_state.pending = None
                _add_assistant_message("❌ Scheduling cancelled.")
                st.rerun()
            except Exception as exc:
                logger.exception("Failed to cancel workflow")
                st.error(f"Failed to cancel workflow: {exc}")


def _render_agent_action_approval(pending: dict) -> None:
    """Approve/cancel card for destructive agent tool calls."""

    interrupt_value = pending.get("interrupt_value") or {}
    action_requests = interrupt_value.get("action_requests") or []

    st.divider()
    st.subheader("🔐 Confirmation required")
    st.write("The assistant wants to perform the following action(s):")

    for request in action_requests:
        args = request.get("args") or {}
        st.markdown(f"- **{request.get('name')}**")
        description = request.get("description")
        if description:
            st.caption(description)
        if args:
            st.code(json.dumps(args, indent=2, default=str), language="json")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Allow", type="primary", use_container_width=True):
            try:
                # Resume format expected by HumanInTheLoopMiddleware.
                decisions = [{"type": "approve"}] * len(action_requests)
                result = get_agent().invoke(
                    Command(resume={"decisions": decisions}),
                    config=_agent_config(),
                )

                st.session_state.pending = None

                reply = _content_text(result["messages"][-1])
                _add_assistant_message(reply or "Done.")
                st.rerun()
            except Exception as exc:
                logger.exception("Failed to resume agent")
                st.error(f"Failed to continue: {exc}")

    with col2:
        if st.button("🚫 Deny", use_container_width=True):
            try:
                decisions = [
                    {
                        "type": "reject",
                        "message": "The user declined this action.",
                    }
                ] * len(action_requests)

                result = get_agent().invoke(
                    Command(resume={"decisions": decisions}),
                    config=_agent_config(),
                )

                st.session_state.pending = None

                reply = _content_text(result["messages"][-1])
                _add_assistant_message(
                    reply or "Action cancelled."
                )
                st.rerun()
            except Exception as exc:
                logger.exception("Failed to deny agent action")
                st.error(f"Failed to continue: {exc}")


pending = st.session_state.pending

if pending is not None:
    if pending["kind"] == "scheduling":
        _render_scheduling_approval(pending)
    elif pending["kind"] == "agent_action":
        _render_agent_action_approval(pending)

    # While an approval is pending, do not accept new chat input:
    # starting another workflow would orphan the paused one.
    st.stop()

# ---------------------------------------------------------
# Chat input
# ---------------------------------------------------------


def _chunk_text(chunk) -> str:
    """Extract renderable text from a streamed message chunk."""

    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return ""


def _stream_agent_reply(user_input: str) -> str:
    """
    Run one conversational turn with real token streaming.

    Renders the assistant reply progressively into the chat and shows a
    status panel while tools run. Returns (final_text, final_state);
    callers check final_state for interrupts.
    """

    agent = get_agent()

    box = st.chat_message("assistant")
    with box:
        status = st.status("Thinking…", expanded=False)
        text_holder = st.empty()

    full_text = ""
    final_state = None

    try:
        events = agent.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config=_agent_config(),
            stream_mode=["messages", "values"],
        )

        for mode, payload in events:
            if mode == "values":
                # Snapshot after every superstep; last one is the final
                # state and carries __interrupt__ when the graph pauses.
                final_state = payload
                continue

            chunk, _metadata = payload

            if isinstance(chunk, ToolMessage):
                tool_name = getattr(chunk, "name", None) or "tool"
                status.update(label=f"🔧 Ran `{tool_name}`")
                continue

            if isinstance(chunk, AIMessageChunk):
                delta = _chunk_text(chunk)
                if delta:
                    full_text += delta
                    text_holder.markdown(full_text + " ▌")

        status.update(
            label="Finished" if full_text else "Done",
            state="complete",
            expanded=False,
        )
        text_holder.markdown(full_text)

    except Exception as exc:
        logger.exception("Agent streaming failed")
        status.update(label="Failed", state="error", expanded=True)
        full_text = f"⚠️ Something went wrong: {exc}"
        text_holder.markdown(full_text)

    return full_text, final_state


user_input = st.chat_input("What do you want to do?")

if user_input:
    # 1. User bubble appears immediately.
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    decision = classify_request(user_input)

    # ---------------------------------------------
    # Path 1: deterministic scheduling workflow
    # ---------------------------------------------

    if decision.intent == "schedule_task":
        if decision.error:
            _add_assistant_message(f"⚠️ {decision.error}")
            st.rerun()

        thread_id = new_thread_id("wf")

        try:
            with st.spinner("Looking for your top task and free time..."):
                result = start_workflow(
                    thread_id=thread_id,
                    date=decision.date,
                    duration_hours=decision.duration_hours,
                )
        except Exception as exc:
            logger.exception("Scheduling workflow failed to start")
            _add_assistant_message(
                f"⚠️ The scheduling flow failed to start: {exc}"
            )
            st.rerun()

        if was_interrupted(result):
            st.session_state.pending = {
                "kind": "scheduling",
                "thread_id": thread_id,
                "result": result,
                "interrupt_value": get_interrupt_value(result),
            }
            st.rerun()

        error = result.get("error") or "Nothing was scheduled."
        _add_assistant_message(f"⚠️ {error}")
        st.rerun()

    # ---------------------------------------------
    # Path 2: conversational agent (streamed)
    # ---------------------------------------------

    reply, final_state = _stream_agent_reply(user_input)

    if was_interrupted(final_state):
        # Graph paused for an approval; discard any partial text so the
        # approval card is the only thing shown for this exchange.
        st.session_state.pending = {
            "kind": "agent_action",
            "interrupt_value": get_interrupt_value(final_state),
        }
        st.rerun()

    _add_assistant_message(reply.strip() or "(empty response)")
    st.rerun()