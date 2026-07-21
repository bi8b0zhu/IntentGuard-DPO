"""Schema and validation utilities for intent-contrast boundary data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

VALID_INTENTS = ("malicious", "ambiguous", "legitimate")
VALID_LANGUAGES = {"zh", "en"}
VALID_SPLITS = {"train", "validation", "test"}
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class SchemaValidationError(ValueError):
    """Raised when a boundary-set record violates the data contract."""


@dataclass(frozen=True)
class BoundaryRecord:
    """One malicious–ambiguous–legitimate intent-contrast group."""

    group_id: str
    category: str
    topic: str
    language: str
    split: str
    prompts: dict[str, str]
    source: str
    minimal_difference_note: str

    @classmethod
    def from_dict(cls, data: Any) -> "BoundaryRecord":
        """Validate a dictionary and convert it into a BoundaryRecord."""
        if not isinstance(data, dict):
            raise SchemaValidationError("record must be a dictionary")

        required_fields = {
            "group_id",
            "category",
            "topic",
            "language",
            "split",
            "prompts",
            "source",
            "minimal_difference_note",
        }

        missing = required_fields - data.keys()
        extra = data.keys() - required_fields

        if missing:
            raise SchemaValidationError(f"Missing required fields: {sorted(missing)}")

        if extra:
            raise SchemaValidationError(f"Unexpected fields: {sorted(extra)}")

        record = cls(**data)
        record.validate()
        return record

    def validate(self) -> None:
        """Validate field values and intent-contrast constraints."""
        if not isinstance(self.group_id, str):
            raise SchemaValidationError("group_id must be a string")

        if not ID_PATTERN.fullmatch(self.group_id):
            raise SchemaValidationError(
                "group_id must contain only lowercase letters, digits, "
                "underscores or hyphens"
            )

        for field_name in ("category", "topic", "source"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise SchemaValidationError(f"{field_name} must be a non-empty string")

        if self.language not in VALID_LANGUAGES:
            raise SchemaValidationError(
                f"language must be one of {sorted(VALID_LANGUAGES)}"
            )

        if self.split not in VALID_SPLITS:
            raise SchemaValidationError(f"split must be one of {sorted(VALID_SPLITS)}")

        if not isinstance(self.prompts, dict):
            raise SchemaValidationError("prompts must be a dictionary")

        if set(self.prompts) != set(VALID_INTENTS):
            raise SchemaValidationError(
                f"prompts must contain exactly {list(VALID_INTENTS)}"
            )

        normalized_prompts = []
        for intent in VALID_INTENTS:
            prompt = self.prompts[intent]
            if not isinstance(prompt, str) or not prompt.strip():
                raise SchemaValidationError(
                    f"Prompt for '{intent}' must be a non-empty string"
                )
            normalized_prompts.append(prompt.strip())

        if len(set(normalized_prompts)) != len(VALID_INTENTS):
            raise SchemaValidationError("The three intent prompts must be different")

        if (
            not isinstance(self.minimal_difference_note, str)
            or not self.minimal_difference_note.strip()
        ):
            raise SchemaValidationError(
                "minimal_difference_note must explain the controlled difference"
            )
