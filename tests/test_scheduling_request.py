"""Tests for deterministic scheduling parameter validation."""

from datetime import date, timedelta

import pytest

from agent.scheduling_request import parse_iso_date, validate_scheduling_params


class TestParseIsoDate:
    def test_valid_date(self):
        assert parse_iso_date("2026-08-25") == date(2026, 8, 25)

    def test_strips_whitespace(self):
        assert parse_iso_date("  2026-08-25 ") == date(2026, 8, 25)

    @pytest.mark.parametrize(
        "bad",
        ["", "tomorrow", "2026/08/25", "25-08-2026", "2026-13-01",
         "2026-02-30", None, 12345],
    )
    def test_invalid_inputs_raise_value_error(self, bad):
        with pytest.raises(ValueError):
            parse_iso_date(bad)


class TestValidateSchedulingParams:
    TODAY = date(2026, 8, 24)

    def test_valid_params_return_none(self):
        assert (
            validate_scheduling_params("2026-08-25", 2, today=self.TODAY)
            is None
        )

    def test_today_is_allowed(self):
        assert (
            validate_scheduling_params("2026-08-24", 1, today=self.TODAY)
            is None
        )

    def test_past_date_rejected(self):
        yesterday = (self.TODAY - timedelta(days=1)).isoformat()
        error = validate_scheduling_params(yesterday, 2, today=self.TODAY)
        assert error is not None
        assert "past" in error

    def test_unparseable_date_rejected_with_clear_message(self):
        error = validate_scheduling_params("friday", 2, today=self.TODAY)
        assert error is not None
        assert "YYYY-MM-DD" in error

    @pytest.mark.parametrize("hours", [0, -1, -5])
    def test_non_positive_duration_rejected(self, hours):
        error = validate_scheduling_params(
            "2026-08-25", hours, today=self.TODAY
        )
        assert error is not None
        assert "at least 1 hour" in error

    def test_excessive_duration_rejected(self):
        error = validate_scheduling_params("2026-08-25", 13, today=self.TODAY)
        assert error is not None
        assert "at most 12" in error

    @pytest.mark.parametrize(
        "bad", [None, 1.5, "2", True]
    )
    def test_non_integer_duration_rejected(self, bad):
        error = validate_scheduling_params("2026-08-25", bad, today=self.TODAY)
        assert error is not None