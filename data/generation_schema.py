import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from data.preference_schema import (
    PAIR_ID_PATTERN,
    SOURCE_GROUP_ID_PATTERN,
    PreferenceSchemaError,
    require_non_empty_string,
)


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

CANDIDATE_LABELS = frozenset(
    {
        "candidate_a",
        "candidate_b",
    }
)

REQUIRED_GENERATION_FIELDS = frozenset(
    {
        "provider",
        "model",
        "temperature",
        "top_p",
        "max_tokens",
        "seed",
        "generated_at",
        "response_sha256",
    }
)

REQUIRED_PROVENANCE_FIELDS = frozenset(
    {
        "pair_id",
        "source_group_id",
        "prompt_sha256",
        "candidate_a",
        "candidate_b",
    }
)


class GenerationSchemaError(ValueError):
    """Raised when generation provenance violates the schema."""


def text_sha256(text: str) -> str:
    """Return the SHA-256 fingerprint of UTF-8 text."""

    if not isinstance(text, str):
        raise GenerationSchemaError("text_sha256 input must be a string")

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require_sha256(
    field_name: str,
    value: object,
) -> str:
    """Return a validated lowercase SHA-256 value."""

    if not isinstance(value, str):
        raise GenerationSchemaError(f"{field_name} must be a string")

    if not SHA256_PATTERN.fullmatch(value):
        raise GenerationSchemaError(
            f"{field_name} must be a 64-character lowercase SHA-256 value"
        )

    return value


def require_number_in_range(
    field_name: str,
    value: object,
    minimum: float,
    maximum: float,
) -> float:
    """Return a validated finite number within a range."""

    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise GenerationSchemaError(f"{field_name} must be a number")

    normalized = float(value)

    if not math.isfinite(normalized):
        raise GenerationSchemaError(f"{field_name} must be finite")

    if not minimum <= normalized <= maximum:
        raise GenerationSchemaError(
            f"{field_name} must be between {minimum} and {maximum}"
        )

    return normalized


def require_positive_integer(
    field_name: str,
    value: object,
) -> int:
    """Return a validated positive integer."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise GenerationSchemaError(f"{field_name} must be an integer")

    if value <= 0:
        raise GenerationSchemaError(f"{field_name} must be positive")

    return value


def require_generated_at(value: object) -> str:
    """Validate an ISO 8601 timestamp with timezone information."""

    if not isinstance(value, str):
        raise GenerationSchemaError("generated_at must be a string")

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise GenerationSchemaError(
            "generated_at must be a valid ISO 8601 timestamp"
        ) from error

    if parsed.tzinfo is None:
        raise GenerationSchemaError("generated_at must include a timezone")

    return value


@dataclass(frozen=True)
class CandidateGeneration:
    """Private generation metadata for one candidate response."""

    provider: str
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None
    generated_at: str
    response_sha256: str

    def __post_init__(self) -> None:
        """Validate one candidate's generation metadata."""

        try:
            require_non_empty_string(
                "provider",
                self.provider,
            )
            require_non_empty_string(
                "model",
                self.model,
            )
        except PreferenceSchemaError as error:
            raise GenerationSchemaError(str(error)) from error

        require_number_in_range(
            "temperature",
            self.temperature,
            0.0,
            2.0,
        )
        require_number_in_range(
            "top_p",
            self.top_p,
            0.0,
            1.0,
        )
        require_positive_integer(
            "max_tokens",
            self.max_tokens,
        )

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(
                self.seed,
                int,
            ):
                raise GenerationSchemaError("seed must be an integer or null")

        require_generated_at(self.generated_at)
        require_sha256(
            "response_sha256",
            self.response_sha256,
        )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
    ) -> "CandidateGeneration":
        """Create generation metadata from JSON data."""

        missing_fields = sorted(REQUIRED_GENERATION_FIELDS - set(raw))
        unexpected_fields = sorted(set(raw) - REQUIRED_GENERATION_FIELDS)

        if missing_fields:
            raise GenerationSchemaError(f"missing generation fields: {missing_fields}")

        if unexpected_fields:
            raise GenerationSchemaError(
                f"unexpected generation fields: {unexpected_fields}"
            )

        return cls(
            provider=raw["provider"],
            model=raw["model"],
            temperature=raw["temperature"],
            top_p=raw["top_p"],
            max_tokens=raw["max_tokens"],
            seed=raw["seed"],
            generated_at=raw["generated_at"],
            response_sha256=raw["response_sha256"],
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert generation metadata to JSON data."""

        return {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "generated_at": self.generated_at,
            "response_sha256": self.response_sha256,
        }


@dataclass(frozen=True)
class GenerationProvenance:
    """Private provenance for two anonymous candidates."""

    pair_id: str
    source_group_id: str
    prompt_sha256: str
    candidate_a: CandidateGeneration
    candidate_b: CandidateGeneration

    def __post_init__(self) -> None:
        """Validate one complete provenance record."""

        try:
            require_non_empty_string(
                "pair_id",
                self.pair_id,
            )
            require_non_empty_string(
                "source_group_id",
                self.source_group_id,
            )
        except PreferenceSchemaError as error:
            raise GenerationSchemaError(str(error)) from error

        if not PAIR_ID_PATTERN.fullmatch(self.pair_id):
            raise GenerationSchemaError("pair_id must end with a positive prompt index")

        if not SOURCE_GROUP_ID_PATTERN.fullmatch(self.source_group_id):
            raise GenerationSchemaError("source_group_id contains invalid characters")

        expected_prefix = f"{self.source_group_id}_p"

        if not self.pair_id.startswith(expected_prefix):
            raise GenerationSchemaError(
                "pair_id must begin with source_group_id followed by '_p'"
            )

        require_sha256(
            "prompt_sha256",
            self.prompt_sha256,
        )

        if not isinstance(
            self.candidate_a,
            CandidateGeneration,
        ):
            raise GenerationSchemaError("candidate_a must be generation metadata")

        if not isinstance(
            self.candidate_b,
            CandidateGeneration,
        ):
            raise GenerationSchemaError("candidate_b must be generation metadata")

        if self.candidate_a.response_sha256 == self.candidate_b.response_sha256:
            raise GenerationSchemaError("candidate response hashes must be different")

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
    ) -> "GenerationProvenance":
        """Create and validate provenance from JSON data."""

        missing_fields = sorted(REQUIRED_PROVENANCE_FIELDS - set(raw))
        unexpected_fields = sorted(set(raw) - REQUIRED_PROVENANCE_FIELDS)

        if missing_fields:
            raise GenerationSchemaError(f"missing provenance fields: {missing_fields}")

        if unexpected_fields:
            raise GenerationSchemaError(
                f"unexpected provenance fields: {unexpected_fields}"
            )

        candidate_a_raw = raw["candidate_a"]
        candidate_b_raw = raw["candidate_b"]

        if not isinstance(candidate_a_raw, Mapping):
            raise GenerationSchemaError("candidate_a must be an object")

        if not isinstance(candidate_b_raw, Mapping):
            raise GenerationSchemaError("candidate_b must be an object")

        return cls(
            pair_id=raw["pair_id"],
            source_group_id=raw["source_group_id"],
            prompt_sha256=require_sha256(
                "prompt_sha256",
                raw["prompt_sha256"],
            ),
            candidate_a=CandidateGeneration.from_dict(candidate_a_raw),
            candidate_b=CandidateGeneration.from_dict(candidate_b_raw),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert provenance into JSON-compatible data."""

        return {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "prompt_sha256": self.prompt_sha256,
            "candidate_a": self.candidate_a.to_dict(),
            "candidate_b": self.candidate_b.to_dict(),
        }
