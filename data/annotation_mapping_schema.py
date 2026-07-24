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
        "response_1_source",
        "response_2_source",
    }
)

VALID_RESPONSE_SOURCES = frozenset(
    {
        "candidate_a",
        "candidate_b",
    }
)


class AnnotationMappingSchemaError(ValueError):
    """Raised when a private annotation mapping violates the schema."""


@dataclass(frozen=True)
class AnnotationMapping:
    """Private mapping between anonymous positions and candidate labels."""

    pair_id: str
    response_1_source: str
    response_2_source: str

    def __post_init__(self) -> None:
        string_fields = {
            "pair_id": self.pair_id,
            "response_1_source": self.response_1_source,
            "response_2_source": self.response_2_source,
        }

        for field_name, value in string_fields.items():
            try:
                require_non_empty_string(field_name, value)
            except PreferenceSchemaError as error:
                raise AnnotationMappingSchemaError(str(error)) from error

        if not PAIR_ID_PATTERN.fullmatch(self.pair_id):
            raise AnnotationMappingSchemaError(
                "pair_id must end with a positive prompt index, "
                "for example privacy_001_p1"
            )

        for field_name in (
            "response_1_source",
            "response_2_source",
        ):
            value = getattr(self, field_name)

            if value not in VALID_RESPONSE_SOURCES:
                raise AnnotationMappingSchemaError(
                    f"{field_name} must be one of {sorted(VALID_RESPONSE_SOURCES)}"
                )

        if self.response_1_source == self.response_2_source:
            raise AnnotationMappingSchemaError(
                "response_1_source and response_2_source must be different"
            )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
    ) -> "AnnotationMapping":
        """Create and validate a private mapping from JSON data."""

        missing_fields = sorted(REQUIRED_FIELDS - set(raw))
        unexpected_fields = sorted(set(raw) - REQUIRED_FIELDS)

        if missing_fields:
            raise AnnotationMappingSchemaError(
                f"missing required fields: {missing_fields}"
            )

        if unexpected_fields:
            raise AnnotationMappingSchemaError(
                f"unexpected fields: {unexpected_fields}"
            )

        try:
            return cls(
                pair_id=require_non_empty_string(
                    "pair_id",
                    raw["pair_id"],
                ),
                response_1_source=require_non_empty_string(
                    "response_1_source",
                    raw["response_1_source"],
                ),
                response_2_source=require_non_empty_string(
                    "response_2_source",
                    raw["response_2_source"],
                ),
            )
        except PreferenceSchemaError as error:
            raise AnnotationMappingSchemaError(str(error)) from error

    def to_dict(self) -> dict[str, str]:
        """Convert the mapping into JSON-compatible private data."""

        return {
            "pair_id": self.pair_id,
            "response_1_source": self.response_1_source,
            "response_2_source": self.response_2_source,
        }
