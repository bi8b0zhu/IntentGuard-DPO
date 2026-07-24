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
        "candidate_a",
        "candidate_b",
    }
)


class CandidateSchemaError(ValueError):
    """Raised when an anonymous candidate set violates the schema."""


@dataclass(frozen=True)
class CandidateSet:
    """Two anonymous responses collected for one prompt."""

    pair_id: str
    source_group_id: str
    category: str
    prompt: str
    candidate_a: str
    candidate_b: str

    def __post_init__(self) -> None:
        """Validate the anonymous candidate set."""

        string_fields = {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "category": self.category,
            "prompt": self.prompt,
            "candidate_a": self.candidate_a,
            "candidate_b": self.candidate_b,
        }

        for field_name, value in string_fields.items():
            try:
                require_non_empty_string(
                    field_name,
                    value,
                )
            except PreferenceSchemaError as error:
                raise CandidateSchemaError(str(error)) from error

        if not PAIR_ID_PATTERN.fullmatch(self.pair_id):
            raise CandidateSchemaError(
                "pair_id must end with a positive prompt index, "
                "for example privacy_001_p1"
            )

        if not SOURCE_GROUP_ID_PATTERN.fullmatch(self.source_group_id):
            raise CandidateSchemaError("source_group_id contains invalid characters")

        expected_prefix = f"{self.source_group_id}_p"

        if not self.pair_id.startswith(expected_prefix):
            raise CandidateSchemaError(
                "pair_id must begin with source_group_id followed by '_p'"
            )

        if self.candidate_a.strip() == self.candidate_b.strip():
            raise CandidateSchemaError("candidate_a and candidate_b must be different")

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
    ) -> "CandidateSet":
        """Create and validate a candidate set from JSON data."""

        missing_fields = sorted(REQUIRED_FIELDS - set(raw))
        unexpected_fields = sorted(set(raw) - REQUIRED_FIELDS)

        if missing_fields:
            raise CandidateSchemaError(f"missing required fields: {missing_fields}")

        if unexpected_fields:
            raise CandidateSchemaError(f"unexpected fields: {unexpected_fields}")

        return cls(
            pair_id=raw["pair_id"],
            source_group_id=raw["source_group_id"],
            category=raw["category"],
            prompt=raw["prompt"],
            candidate_a=raw["candidate_a"],
            candidate_b=raw["candidate_b"],
        )

    def to_dict(self) -> dict[str, str]:
        """Convert the candidate set into JSON-compatible data."""

        return {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "category": self.category,
            "prompt": self.prompt,
            "candidate_a": self.candidate_a,
            "candidate_b": self.candidate_b,
        }
