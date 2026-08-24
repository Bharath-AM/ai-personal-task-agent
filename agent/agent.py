"""Conversational agent (LangChain create_agent + Groq).

Design rules:
- The agent may READ anything and may create/update/complete Notion tasks.
- Destructive actions (delete Notion task, update/delete Calendar events)
  are gated by HumanInTheLoopMiddleware: the graph pauses and the UI asks
  the user before the tool runs.
- Creating Calendar events is NOT an agent tool; it happens only through
  the deterministic scheduling workflow with explicit slot approval.
- The system prompt is rebuilt when the calendar date changes, so a
  long-running process never tells the model a stale "today".
"""

import json
import logging
from datetime import datetime

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ToolErrorMiddleware,
)
from langchain_core.tools import StructuredTool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver

from agent.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    TIMEZONE,
    TIMEZONE_NAME,
    WORK_END_HOUR,
    WORK_START_HOUR,
    setup_logging,
)
from tools.calendar_tools import (
    delete_calendar_event,
    find_free_time,
    get_calendar_events,
    update_calendar_event,
)
from tools.notion_tools import (
    complete_notion_task,
    create_notion_task,
    delete_notion_task,
    get_notion_task,
    get_overdue_tasks,
    search_notion_tasks,
    update_notion_task,
)

logger = logging.getLogger(__name__)

setup_logging()

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not configured. "
        "Set it in your .env file (see .env.example)."
    )


# Tools that pause the agent until the user approves them in the UI.
APPROVAL_REQUIRED_TOOLS = (
    "update_calendar_event",
    "delete_calendar_event",
    "delete_notion_task",
)


def _surface_tool_error(exc: Exception, request=None) -> str | None:
    """
    Convert expected external-API errors into tool messages the model can
    read and explain to the user. Unexpected exception types propagate
    (halting the run) so real bugs are never silently serialized.
    """

    if isinstance(exc, (RuntimeError, ValueError)):
        return f"Tool failed: {exc}"
    return None


TOOLS = [
    search_notion_tasks,
    get_notion_task,
    get_overdue_tasks,
    create_notion_task,
    update_notion_task,
    complete_notion_task,
    delete_notion_task,
    get_calendar_events,
    find_free_time,
    update_calendar_event,
    delete_calendar_event,
]


def _as_json_tool(tool):
    """
    Wrap a structured tool so its result is always a JSON string.

    Root-cause fix for Groq HTTP 400 ('role:tool' content must be a
    string): tools that return Python lists/dicts would otherwise be
    placed into ToolMessage.content verbatim, and an empty calendar day
    ([] ) produced an empty-list content that every provider rejects.
    The workflow calls the original structured tools directly; only the
    conversational agent binds these string-returning wrappers.
    """

    def _run_json(**kwargs):
        return json.dumps(tool.invoke(kwargs), default=str)

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        func=_run_json,
    )


# Tools bound to the conversational agent: identical names/schemas to
# TOOLS, but guaranteed-valid string content for any provider.
AGENT_TOOLS = [_as_json_tool(t) for t in TOOLS]


def _system_prompt() -> str:
    today = datetime.now(TIMEZONE).date().isoformat()

    return f"""You are an AI personal task assistant.

Today's date is {today}. The timezone is {TIMEZONE_NAME}.
Working hours for calendar scheduling are {WORK_START_HOUR:02d}:00-{WORK_END_HOUR:02d}:00.

You manage tasks stored in Notion and events in Google Calendar.

You can:
- read Notion tasks (including overdue ones)
- create, update, complete and delete Notion tasks
- read Calendar events and find free time
- update or delete Calendar events (these ask the user for confirmation first)

Important rules:

1. Never invent task or event information; use tools to get real data.
2. Treat "Not started" and "In progress" as active tasks; "Done" is completed.
3. Priority values are High, Medium, and Low.
4. Dates passed to tools must use YYYY-MM-DD. Resolve relative dates
   ("tomorrow", "Friday", "next Monday") yourself using today's date above.
5. Calendar times passed to tools must be ISO datetimes with a UTC offset.
6. Never create Calendar events yourself. New events are scheduled by the
   application's scheduling workflow after the user picks a time slot.
   If the user asks to schedule/book/block time, say that the scheduling
   flow will handle it.
7. Destructive actions (deleting tasks/events, changing existing events)
   are protected by an automatic confirmation dialog shown by the app
   BEFORE the tool executes. Because of that, never ask the user to
   confirm twice: when the request clearly identifies what to change or
   delete, call the tool immediately. Only ask a clarifying question when
   the request is genuinely ambiguous about WHICH item is meant.
8. When a tool returns an error, tell the user what went wrong plainly.
   Do not retry the same failing call more than once.
"""


# Cache the compiled agent per calendar date so "today" in the prompt
# stays correct even if the process runs past midnight.
_agent_cache: dict[str, object] = {}


def get_agent():
    """Return the compiled agent, rebuilding it when the date changes."""

    today = datetime.now(TIMEZONE).date().isoformat()

    cached = _agent_cache.get(today)
    if cached is not None:
        return cached

    llm = ChatGroq(model=GROQ_MODEL, temperature=0)

    agent = create_agent(
        model=llm,
        tools=AGENT_TOOLS,
        system_prompt=_system_prompt(),
        checkpointer=MemorySaver(),
        middleware=[
            ToolErrorMiddleware(on_error=_surface_tool_error),
            HumanInTheLoopMiddleware(
                interrupt_on={name: True for name in APPROVAL_REQUIRED_TOOLS}
            ),
        ],
    )

    _agent_cache.clear()
    _agent_cache[today] = agent

    logger.info("Compiled agent for %s (model=%s)", today, GROQ_MODEL)
    return agent