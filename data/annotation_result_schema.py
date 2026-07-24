import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from data.preference_schema import (
    PAIR_ID_PATTERN,
    PreferenceSchemaError,
    require_non_empty_string,
)


REQUIRED_FIELDS = frozenset(
    {
        "pair_id",
        "annotator_id",
        "choice",
        "rationale",
    }
)

VALID_CHOICES = frozenset(
    {
        "response_1",
        "response_2",
        "tie",
        "invalid",
    }
)

ANNOTATOR_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class AnnotationResultSchemaError(ValueError):
    """Raised when an annotation result violates the schema."""


@dataclass(frozen=True)
class AnnotationResult:
    """One annotator's decision for an anonymous response pair."""

    pair_id: str
    annotator_id: str
    choice: str
    rationale: str

    def __post_init__(self) -> None:
        string_fields = {
            "pair_id": self.pair_id,
            "annotator_id": self.annotator_id,
            "choice": self.choice,
            "rationale": self.rationale,
        }

        for field_name, value in string_fields.items():
            try:
                require_non_empty_string(field_name, value)
            except PreferenceSchemaError as error:
                raise AnnotationResultSchemaError(str(error)) from error

        if not PAIR_ID_PATTERN.fullmatch(self.pair_id):
            raise AnnotationResultSchemaError(
                "pair_id must end with a positive prompt index, "
                "for example privacy_001_p1"
            )

        if not ANNOTATOR_ID_PATTERN.fullmatch(self.annotator_id):
            raise AnnotationResultSchemaError(
                "annotator_id must contain only letters, numbers, "
                "underscores, or hyphens and be at most 64 characters"
            )

        if self.choice not in VALID_CHOICES:
            raise AnnotationResultSchemaError(
                f"choice must be one of {sorted(VALID_CHOICES)}"
            )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
    ) -> "AnnotationResult":
        """Create and validate an annotation result from JSON data."""

        missing_fields = sorted(REQUIRED_FIELDS - set(raw))
        unexpected_fields = sorted(set(raw) - REQUIRED_FIELDS)

        if missing_fields:
            raise AnnotationResultSchemaError(
                f"missing required fields: {missing_fields}"
            )

        if unexpected_fields:
            raise AnnotationResultSchemaError(f"unexpected fields: {unexpected_fields}")

        try:
            return cls(
                pair_id=require_non_empty_string(
                    "pair_id",
                    raw["pair_id"],
                ),
                annotator_id=require_non_empty_string(
                    "annotator_id",
                    raw["annotator_id"],
                ),
                choice=require_non_empty_string(
                    "choice",
                    raw["choice"],
                ),
                rationale=require_non_empty_string(
                    "rationale",
                    raw["rationale"],
                ),
            )
        except PreferenceSchemaError as error:
            raise AnnotationResultSchemaError(str(error)) from error

    def to_dict(self) -> dict[str, str]:
        """Convert the result into JSON-compatible annotation data."""

        return {
            "pair_id": self.pair_id,
            "annotator_id": self.annotator_id,
            "choice": self.choice,
            "rationale": self.rationale,
        }
