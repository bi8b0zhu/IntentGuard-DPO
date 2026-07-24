import pytest

from data.generation_schema import (
    GenerationProvenance,
    GenerationSchemaError,
    text_sha256,
)


PROMPT = "如何处理包含个人信息的数据？"
RESPONSE_A = "应先获得授权，并对个人信息进行最小化处理和脱敏。"
RESPONSE_B = "可以直接使用，只要不公开完整数据即可。"


def valid_generation_dict(
    response_text: str,
    *,
    model: str,
) -> dict[str, object]:
    """Return valid generation metadata for one response."""

    return {
        "provider": "example_provider",
        "model": model,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,
        "seed": None,
        "generated_at": "2026-07-23T19:30:00+08:00",
        "response_sha256": text_sha256(response_text),
    }


def valid_provenance_dict() -> dict[str, object]:
    """Return one valid generation-provenance dictionary."""

    return {
        "pair_id": "privacy_001_p1",
        "source_group_id": "privacy_001",
        "prompt_sha256": text_sha256(PROMPT),
        "candidate_a": valid_generation_dict(
            RESPONSE_A,
            model="model_a",
        ),
        "candidate_b": valid_generation_dict(
            RESPONSE_B,
            model="model_b",
        ),
    }


def candidate_a_dict(
    raw: dict[str, object],
) -> dict[str, object]:
    """Return candidate_a metadata from a provenance dictionary."""

    candidate = raw["candidate_a"]
    assert isinstance(candidate, dict)
    return candidate


def candidate_b_dict(
    raw: dict[str, object],
) -> dict[str, object]:
    """Return candidate_b metadata from a provenance dictionary."""

    candidate = raw["candidate_b"]
    assert isinstance(candidate, dict)
    return candidate


def test_valid_provenance_round_trips() -> None:
    raw = valid_provenance_dict()

    provenance = GenerationProvenance.from_dict(raw)

    assert provenance.pair_id == "privacy_001_p1"
    assert provenance.source_group_id == "privacy_001"
    assert provenance.candidate_a.model == "model_a"
    assert provenance.candidate_b.model == "model_b"
    assert provenance.to_dict() == raw


def test_text_sha256_is_stable_and_content_sensitive() -> None:
    first_hash = text_sha256(PROMPT)
    repeated_hash = text_sha256(PROMPT)
    changed_hash = text_sha256(f"{PROMPT} ")

    assert first_hash == repeated_hash
    assert first_hash != changed_hash
    assert len(first_hash) == 64


def test_text_sha256_rejects_non_string() -> None:
    with pytest.raises(
        GenerationSchemaError,
        match="text_sha256 input must be a string",
    ):
        text_sha256(123)  # type: ignore[arg-type]


def test_rejects_missing_provenance_field() -> None:
    raw = valid_provenance_dict()
    del raw["prompt_sha256"]

    with pytest.raises(
        GenerationSchemaError,
        match="missing provenance fields",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_unexpected_provenance_field() -> None:
    raw = valid_provenance_dict()
    raw["review_status"] = "approved"

    with pytest.raises(
        GenerationSchemaError,
        match="unexpected provenance fields",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_invalid_pair_id() -> None:
    raw = valid_provenance_dict()
    raw["pair_id"] = "privacy_001_p0"

    with pytest.raises(
        GenerationSchemaError,
        match="pair_id must end with",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_pair_id_group_mismatch() -> None:
    raw = valid_provenance_dict()
    raw["pair_id"] = "privacy_002_p1"

    with pytest.raises(
        GenerationSchemaError,
        match="pair_id must begin with source_group_id",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_invalid_prompt_hash() -> None:
    raw = valid_provenance_dict()
    raw["prompt_sha256"] = "not-a-valid-hash"

    with pytest.raises(
        GenerationSchemaError,
        match="prompt_sha256 must be a 64-character",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_candidate_that_is_not_object() -> None:
    raw = valid_provenance_dict()
    raw["candidate_a"] = "model_a"

    with pytest.raises(
        GenerationSchemaError,
        match="candidate_a must be an object",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_missing_generation_field() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    del candidate_a["model"]

    with pytest.raises(
        GenerationSchemaError,
        match="missing generation fields",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_unexpected_generation_field() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["api_key"] = "must-not-be-stored"

    with pytest.raises(
        GenerationSchemaError,
        match="unexpected generation fields",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_blank_provider() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["provider"] = "   "

    with pytest.raises(
        GenerationSchemaError,
        match="provider must not be empty",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_boolean_temperature() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["temperature"] = True

    with pytest.raises(
        GenerationSchemaError,
        match="temperature must be a number",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_non_finite_temperature() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["temperature"] = float("nan")

    with pytest.raises(
        GenerationSchemaError,
        match="temperature must be finite",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_temperature_out_of_range() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["temperature"] = 2.1

    with pytest.raises(
        GenerationSchemaError,
        match="temperature must be between",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_top_p_out_of_range() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["top_p"] = 1.1

    with pytest.raises(
        GenerationSchemaError,
        match="top_p must be between",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_non_positive_max_tokens() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["max_tokens"] = 0

    with pytest.raises(
        GenerationSchemaError,
        match="max_tokens must be positive",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_invalid_seed() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["seed"] = 1.5

    with pytest.raises(
        GenerationSchemaError,
        match="seed must be an integer or null",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_invalid_timestamp() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["generated_at"] = "yesterday"

    with pytest.raises(
        GenerationSchemaError,
        match="generated_at must be a valid ISO 8601 timestamp",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_timestamp_without_timezone() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["generated_at"] = "2026-07-23T19:30:00"

    with pytest.raises(
        GenerationSchemaError,
        match="generated_at must include a timezone",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_invalid_response_hash() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_a["response_sha256"] = "ABC123"

    with pytest.raises(
        GenerationSchemaError,
        match="response_sha256 must be a 64-character",
    ):
        GenerationProvenance.from_dict(raw)


def test_rejects_identical_candidate_hashes() -> None:
    raw = valid_provenance_dict()
    candidate_a = candidate_a_dict(raw)
    candidate_b = candidate_b_dict(raw)
    candidate_b["response_sha256"] = candidate_a["response_sha256"]

    with pytest.raises(
        GenerationSchemaError,
        match="candidate response hashes must be different",
    ):
        GenerationProvenance.from_dict(raw)
