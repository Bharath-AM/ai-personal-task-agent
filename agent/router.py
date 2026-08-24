"""Intent classification and parameter extraction.

Replaces the previous keyword matcher, which misfired in both directions
(e.g. "what's my schedule today?" triggered the booking workflow, while
"add a meeting to my calendar" did not).

A single LLM call classifies the request and extracts scheduling
parameters. Any LLM failure degrades safely to the plain-chat path.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from agent.config import (
    DEFAULT_DURATION_HOURS,
    GROQ_API_KEY,
    GROQ_MODEL,
    MAX_DURATION_HOURS,
    TIMEZONE,
)

logger = logging.getLogger(__name__)


class ExtractedIntent(BaseModel):
    """Schema the extraction LLM must fill in."""

    intent: Literal["chat", "schedule_task"] = Field(
        description=(
            "'schedule_task' if the user wants to book/block time on their "
            "calendar (for themselves or for a task). 'chat' for everything "
            "else: questions, reading tasks/events, creating/updating Notion "
            "tasks, greetings, small talk."
        )
    )

    date: str | None = Field(
        default=None,
        description=(
            "Target calendar date as YYYY-MM-DD, resolved from the user's "
            "words. Use the reference date given in the prompt. Null only "
            "for 'chat'."
        ),
    )

    duration_hours: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description=(
            "How many hours to book, if the user said. Null if unspecified "
            "or for 'chat'."
        ),
    )


@dataclass
class IntentDecision:
    """Result of classifying one user message."""

    intent: Literal["chat", "schedule_task"]
    date: str | None = None
    duration_hours: int | None = None
    # Set when the request looks like scheduling but its parameters are
    # unusable (past date, unparseable date, bad duration). The UI shows
    # this instead of silently booking the wrong thing.
    error: str | None = None


_EXTRACTION_PROMPT = """You classify user requests for a personal task assistant.

Today's date is {today} ({tz_name}).

Rules for resolving dates:
- "today" -> {today}
- "tomorrow" -> {tomorrow}
- "day after tomorrow" -> {day_after}
- A weekday name means the NEXT occurrence of that weekday (including next
  week if this week's has already passed).
- If no date is given for a scheduling request, use {today}.

Rules for duration:
- Convert minutes to hours where sensible (90 minutes -> 2 hours is NOT
  correct; round half hours up to the next whole hour, e.g. 90 minutes -> 2,
  30 minutes -> 1).
- If the user gives no duration, leave duration_hours null.

Classify as "schedule_task" ONLY when the user wants new time blocked on
their calendar. Reading a schedule, listing tasks, editing Notion tasks,
or asking questions is "chat".
"""


def _build_prompt() -> str:
    now = datetime.now(TIMEZONE)
    today = now.date()
    return _EXTRACTION_PROMPT.format(
        today=today.isoformat(),
        tomorrow=(today + timedelta(days=1)).isoformat(),
        day_after=(today + timedelta(days=2)).isoformat(),
        tz_name=TIMEZONE.key,
    )


def _validate(decision: IntentDecision) -> IntentDecision:
    """Deterministic post-validation of LLM output."""

    if decision.intent != "schedule_task":
        return decision

    today = datetime.now(TIMEZONE).date()

    if not decision.date:
        decision.date = today.isoformat()

    try:
        parsed = datetime.strptime(decision.date, "%Y-%m-%d").date()
    except ValueError:
        decision.error = (
            f"I couldn't understand the date {decision.date!r}. "
            "Please give a date like 2026-08-25, 'tomorrow', or a weekday."
        )
        return decision

    if parsed < today:
        decision.error = (
            f"{decision.date} is in the past. Please pick today or a future date."
        )
        return decision

    if decision.duration_hours is None:
        decision.duration_hours = DEFAULT_DURATION_HOURS

    if not (1 <= decision.duration_hours <= MAX_DURATION_HOURS):
        decision.error = (
            f"Duration must be between 1 and {MAX_DURATION_HOURS} hours, "
            f"got {decision.duration_hours}."
        )

    return decision


def classify_request(user_input: str) -> IntentDecision:
    """
    Classify one user message.

    Returns an IntentDecision. Never raises: on any LLM failure the
    request is treated as plain chat, which is the safe default (the
    conversational agent can still answer, and no external state changes).
    """

    if not user_input or not user_input.strip():
        return IntentDecision(intent="chat")

    if not GROQ_API_KEY:
        logger.warning("GROQ_API_KEY missing; falling back to chat intent")
        return IntentDecision(intent="chat")

    try:
        llm = ChatGroq(model=GROQ_MODEL, temperature=0)
        extractor = llm.with_structured_output(ExtractedIntent)

        result: ExtractedIntent = extractor.invoke(
            [
                SystemMessage(content=_build_prompt()),
                HumanMessage(content=user_input),
            ]
        )

    except Exception:
        logger.exception("Intent extraction failed; treating input as chat")
        return IntentDecision(intent="chat")

    decision = IntentDecision(
        intent=result.intent,
        date=result.date,
        duration_hours=result.duration_hours,
    )

    return _validate(decision)