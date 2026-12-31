"""Validate the SEC request before any RAG dependencies or storage are used."""
from datetime import date
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .planner import sanitize_user_text


class FilingsError(Exception):
    """A stable, public error code for the filings workflow."""


class FilingsFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ticker: str | None = Field(default=None, pattern=r"^[A-Z]{1,5}(?:[.-][A-Z]{1,3})?$")
    form: Literal["10-K", "10-Q"] | None = None
    period: str | None = None
    periods: list[str] | None = Field(default=None, min_length=2, max_length=2)
    as_of: str | None = None
    as_of_operator: Literal["<", "<=", "=="] | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_blank_options(cls, values):
        if isinstance(values, dict) and any(value is None or value == "" for value in values.values()):
            raise ValueError("Omit unset filters")
        return values

    @field_validator("ticker", "form", "period", mode="before")
    @classmethod
    def normalize_label(cls, value):
        if isinstance(value, str):
            value = value.strip().upper()
            if not value:
                raise ValueError("Omit blank labels")
        return value

    @staticmethod
    def iso_date(value: str) -> str:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError("Expected an ISO calendar date")
        return date.fromisoformat(value).isoformat()

    @classmethod
    def normalize_period(cls, value: str) -> str:
        value = value.strip().upper()
        if re.fullmatch(r"FY[0-9]{4}(?:-Q[1-4])?", value):
            return value
        return cls.iso_date(value)

    @field_validator("period")
    @classmethod
    def validate_period(cls, value: str) -> str:
        return cls.normalize_period(value)

    @field_validator("periods")
    @classmethod
    def validate_periods(cls, values: list[str]) -> list[str]:
        periods = [cls.normalize_period(value) for value in values]
        if len(set(periods)) != 2:
            raise ValueError("Comparison periods must differ")
        return periods

    @field_validator("as_of")
    @classmethod
    def validate_date(cls, value: str) -> str:
        return cls.iso_date(value)

    @model_validator(mode="after")
    def validate_combinations(self):
        if self.period and self.periods:
            raise ValueError("Specify one period or two comparison periods")
        if self.as_of_operator and not self.as_of:
            raise ValueError("A cutoff operator requires a date")
        return self


class FilingsMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["filings_qa"]
    source: str | None = Field(default=None, max_length=100)
    filters: FilingsFilters = Field(default_factory=FilingsFilters)

    @field_validator("source")
    @classmethod
    def validate_source(cls, value: str | None) -> str:
        if value is None or "\x00" in value:
            raise ValueError("Invalid source")
        value.encode("utf-8")
        return value

    def validated_filters(self) -> dict:
        filters = self.filters.model_dump(exclude_unset=True)
        if "as_of" in filters:
            filters.setdefault("as_of_operator", "<=")
        return filters


def task_mode(meta: dict | None) -> str:
    meta = meta or {}
    mode = meta.get("mode", "market")
    if mode not in ("market", "filings_qa") or (mode == "market" and "filters" in meta):
        raise FilingsError("invalid_task_metadata")
    return mode


def validate_filings_request(text: str, meta: dict) -> tuple[str, FilingsMetadata]:
    try:
        clean = sanitize_user_text(text)
    except ValueError:
        raise FilingsError("filings_question_too_long") from None
    if not clean:
        raise FilingsError("filings_question_required")
    try:
        clean.encode("utf-8")
    except UnicodeError:
        raise FilingsError("invalid_filings_question") from None
    if "\x00" in clean:
        raise FilingsError("invalid_filings_question")
    try:
        return clean, FilingsMetadata.model_validate(meta)
    except ValueError:
        raise FilingsError("invalid_filings_metadata") from None
