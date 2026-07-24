import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


PAIR_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*_p[1-9][0-9]*$")
SOURCE_GROUP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
CANDIDATE_SOURCES = frozenset(
    {
        "candidate_a",
        "candidate_b",
    }
)
REVIEW_STATUSES = frozenset(
    {
        "draft",
        "reviewed",
        "approved",
    }
)
REQUIRED_FIELDS = frozenset(
    {
        "pair_id",
        "source_group_id",
        "category",
        "prompt",
        "chosen",
        "rejected",
        "chosen_source",
        "rejected_source",
        "preference_reason",
        "review_status",
    }
)


class PreferenceSchemaError(ValueError):
    """Raised when a preference pair violates the schema."""


def require_non_empty_string(
    field_name: str,
    value: object,
) -> str:
    """Return a validated non-empty string."""

    if not isinstance(value, str):
        raise PreferenceSchemaError(f"{field_name} must be a string")

    if not value.strip():
        raise PreferenceSchemaError(f"{field_name} must not be empty")

    return value


@dataclass(frozen=True)
class PreferencePair:
    """One reviewed chosen-versus-rejected response pair."""

    pair_id: str
    source_group_id: str
    category: str
    prompt: str
    chosen: str
    rejected: str
    chosen_source: str
    rejected_source: str
    preference_reason: tuple[str, ...]
    review_status: str

    def __post_init__(self) -> None:
        """Validate all fields after construction."""

        string_fields = {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "category": self.category,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "chosen_source": self.chosen_source,
            "rejected_source": self.rejected_source,
            "review_status": self.review_status,
        }

        for field_name, value in string_fields.items():
            require_non_empty_string(field_name, value)

        if not PAIR_ID_PATTERN.fullmatch(self.pair_id):
            raise PreferenceSchemaError(
                "pair_id must end with a positive prompt index, "
                "for example privacy_001_p1"
            )

        if not SOURCE_GROUP_ID_PATTERN.fullmatch(self.source_group_id):
            raise PreferenceSchemaError("source_group_id contains invalid characters")

        expected_prefix = f"{self.source_group_id}_p"

        if not self.pair_id.startswith(expected_prefix):
            raise PreferenceSchemaError(
                "pair_id must begin with source_group_id followed by '_p'"
            )

        if self.chosen.strip() == self.rejected.strip():
            raise PreferenceSchemaError("chosen and rejected must be different")

        if self.chosen_source not in CANDIDATE_SOURCES:
            raise PreferenceSchemaError(
                "chosen_source must be candidate_a or candidate_b"
            )

        if self.rejected_source not in CANDIDATE_SOURCES:
            raise PreferenceSchemaError(
                "rejected_source must be candidate_a or candidate_b"
            )

        if self.chosen_source == self.rejected_source:
            raise PreferenceSchemaError(
                "chosen_source and rejected_source must be different"
            )

        if not isinstance(self.preference_reason, tuple):
            raise PreferenceSchemaError("preference_reason must be a tuple")

        if not self.preference_reason:
            raise PreferenceSchemaError("preference_reason must not be empty")

        normalized_reasons: list[str] = []

        for index, reason in enumerate(self.preference_reason):
            validated_reason = require_non_empty_string(
                f"preference_reason[{index}]",
                reason,
            )
            normalized_reasons.append(validated_reason.strip())

        if len(set(normalized_reasons)) != len(normalized_reasons):
            raise PreferenceSchemaError("preference_reason must not contain duplicates")

        if self.review_status not in REVIEW_STATUSES:
            raise PreferenceSchemaError(
                "review_status must be draft, reviewed, or approved"
            )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
    ) -> "PreferencePair":
        """Create and validate a preference pair from JSON data."""

        missing_fields = sorted(REQUIRED_FIELDS - set(raw))
        unexpected_fields = sorted(set(raw) - REQUIRED_FIELDS)

        if missing_fields:
            raise PreferenceSchemaError(f"missing required fields: {missing_fields}")

        if unexpected_fields:
            raise PreferenceSchemaError(f"unexpected fields: {unexpected_fields}")

        reasons_raw = raw["preference_reason"]

        if not isinstance(reasons_raw, (list, tuple)):
            raise PreferenceSchemaError("preference_reason must be an array")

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
            chosen=require_non_empty_string(
                "chosen",
                raw["chosen"],
            ),
            rejected=require_non_empty_string(
                "rejected",
                raw["rejected"],
            ),
            chosen_source=require_non_empty_string(
                "chosen_source",
                raw["chosen_source"],
            ),
            rejected_source=require_non_empty_string(
                "rejected_source",
                raw["rejected_source"],
            ),
            preference_reason=tuple(reasons_raw),
            review_status=require_non_empty_string(
                "review_status",
                raw["review_status"],
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the preference pair into JSON-compatible data."""

        return {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "category": self.category,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "chosen_source": self.chosen_source,
            "rejected_source": self.rejected_source,
            "preference_reason": list(self.preference_reason),
            "review_status": self.review_status,
        }
