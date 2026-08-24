"""Deterministic validation helpers for scheduling requests.

The LLM extracts intent/parameters (see agent.router); this module is the
safety net that validates them before anything touches external state.
All functions here are pure and side-effect free.
"""

from datetime import date, datetime


def parse_iso_date(value: str) -> date:
    """
    Parse a YYYY-MM-DD string.

    Raises ValueError with a clear message for anything else.
    """

    if not isinstance(value, str):
        raise ValueError(f"Date must be a string, got {type(value).__name__}")

    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(
            f"Invalid date {value!r}: expected YYYY-MM-DD format"
        ) from None


def validate_scheduling_params(
    date_str: str,
    duration_hours: int,
    today: date | None = None,
) -> str | None:
    """
    Validate scheduling parameters before starting the booking workflow.

    Returns an error message string when invalid, or None when valid.
    """

    reference = today or date.today()

    try:
        target = parse_iso_date(date_str)
    except ValueError as exc:
        return str(exc)

    if target < reference:
        return (
            f"{date_str} is in the past. "
            "Please pick today or a future date."
        )

    if not isinstance(duration_hours, int) or isinstance(duration_hours, bool):
        return f"Duration must be a whole number of hours, got {duration_hours!r}."

    if duration_hours < 1:
        return "Duration must be at least 1 hour."

    if duration_hours > 12:
        return "Duration must be at most 12 hours."

    return None