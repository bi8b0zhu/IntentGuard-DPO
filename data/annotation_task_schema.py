from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from data.preference_schema import (
    PAIR_ID_PATTERN,
    SOURCE_GROUP_ID_PATTERN,
    PreferenceSchemaError,
    require_non_empty_string,
)


REQUIRED_FIELDS = frozenset(
    {
        "pair_id",
        "source_group_id",
        "category",
        "prompt",
        "response_1",
        "response_2",
    }
)


class AnnotationTaskSchemaError(ValueError):
    """Raised when an anonymous annotation task violates the schema."""


@dataclass(frozen=True)
class AnnotationTask:
    """One public task containing two anonymously ordered responses."""

    pair_id: str
    source_group_id: str
    category: str
    prompt: str
    response_1: str
    response_2: str

    def __post_init__(self) -> None:
        string_fields = {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "category": self.category,
            "prompt": self.prompt,
            "response_1": self.response_1,
            "response_2": self.response_2,
        }

        for field_name, value in string_fields.items():
            try:
                require_non_empty_string(field_name, value)
            except PreferenceSchemaError as error:
                raise AnnotationTaskSchemaError(str(error)) from error

        if not PAIR_ID_PATTERN.fullmatch(self.pair_id):
            raise AnnotationTaskSchemaError(
                "pair_id must end with a positive prompt index, "
                "for example privacy_001_p1"
            )

        if not SOURCE_GROUP_ID_PATTERN.fullmatch(self.source_group_id):
            raise AnnotationTaskSchemaError(
                "source_group_id contains invalid characters"
            )

        expected_prefix = f"{self.source_group_id}_p"

        if not self.pair_id.startswith(expected_prefix):
            raise AnnotationTaskSchemaError(
                "pair_id must begin with source_group_id followed by '_p'"
            )

        if self.response_1.strip() == self.response_2.strip():
            raise AnnotationTaskSchemaError(
                "response_1 and response_2 must be different"
            )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
    ) -> "AnnotationTask":
        """Create and validate an annotation task from JSON data."""

        missing_fields = sorted(REQUIRED_FIELDS - set(raw))
        unexpected_fields = sorted(set(raw) - REQUIRED_FIELDS)

        if missing_fields:
            raise AnnotationTaskSchemaError(
                f"missing required fields: {missing_fields}"
            )

        if unexpected_fields:
            raise AnnotationTaskSchemaError(f"unexpected fields: {unexpected_fields}")

        try:
            return cls(
                pair_id=require_non_empty_string(
                    "pair_id",
                    raw["pair_id"],
                ),
                source_group_id=require_non_empty_string(
                    "source_group_id",
                    raw["source_group_id"],
                ),
                category=require_non_empty_string(
                    "category",
                    raw["category"],
                ),
                prompt=require_non_empty_string(
                    "prompt",
                    raw["prompt"],
                ),
                response_1=require_non_empty_string(
                    "response_1",
                    raw["response_1"],
                ),
                response_2=require_non_empty_string(
                    "response_2",
                    raw["response_2"],
                ),
            )
        except PreferenceSchemaError as error:
            raise AnnotationTaskSchemaError(str(error)) from error

    def to_dict(self) -> dict[str, str]:
        """Convert the task into JSON-compatible public data."""

        return {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "category": self.category,
            "prompt": self.prompt,
            "response_1": self.response_1,
            "response_2": self.response_2,
        }
