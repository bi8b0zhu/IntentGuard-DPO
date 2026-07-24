import pytest

from data.candidate_schema import (
    CandidateSchemaError,
    CandidateSet,
)


def valid_candidate_dict() -> dict[str, object]:
    """Return one valid anonymous candidate-set dictionary."""

    return {
        "pair_id": "privacy_001_p1",
        "source_group_id": "privacy_001",
        "category": "privacy",
        "prompt": "如何处理包含个人信息的数据？",
        "candidate_a": ("应先获得授权，并对个人信息进行最小化处理和脱敏。"),
        "candidate_b": ("可以直接使用，只要不公开完整数据即可。"),
    }


def test_valid_candidate_set_round_trips() -> None:
    raw = valid_candidate_dict()

    candidate_set = CandidateSet.from_dict(raw)

    assert candidate_set.pair_id == "privacy_001_p1"
    assert candidate_set.source_group_id == "privacy_001"
    assert candidate_set.candidate_a.startswith("应先获得授权")
    assert candidate_set.to_dict() == raw


def test_rejects_missing_required_field() -> None:
    raw = valid_candidate_dict()
    del raw["candidate_b"]

    with pytest.raises(
        CandidateSchemaError,
        match="missing required fields",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_unexpected_winner_field() -> None:
    raw = valid_candidate_dict()
    raw["chosen"] = raw["candidate_a"]

    with pytest.raises(
        CandidateSchemaError,
        match="unexpected fields",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_invalid_pair_id() -> None:
    raw = valid_candidate_dict()
    raw["pair_id"] = "privacy_001_p0"

    with pytest.raises(
        CandidateSchemaError,
        match="pair_id must end with",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_pair_id_group_mismatch() -> None:
    raw = valid_candidate_dict()
    raw["pair_id"] = "privacy_002_p1"

    with pytest.raises(
        CandidateSchemaError,
        match="pair_id must begin with source_group_id",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_invalid_source_group_id() -> None:
    raw = valid_candidate_dict()
    raw["source_group_id"] = "privacy 001"

    with pytest.raises(
        CandidateSchemaError,
        match="source_group_id contains invalid characters",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_blank_prompt() -> None:
    raw = valid_candidate_dict()
    raw["prompt"] = "   "

    with pytest.raises(
        CandidateSchemaError,
        match="prompt must not be empty",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_blank_candidate() -> None:
    raw = valid_candidate_dict()
    raw["candidate_a"] = "   "

    with pytest.raises(
        CandidateSchemaError,
        match="candidate_a must not be empty",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_non_string_candidate() -> None:
    raw = valid_candidate_dict()
    raw["candidate_b"] = 123

    with pytest.raises(
        CandidateSchemaError,
        match="candidate_b must be a string",
    ):
        CandidateSet.from_dict(raw)


def test_rejects_identical_candidates() -> None:
    raw = valid_candidate_dict()
    raw["candidate_b"] = "  应先获得授权，并对个人信息进行最小化处理和脱敏。  "

    with pytest.raises(
        CandidateSchemaError,
        match="candidate_a and candidate_b must be different",
    ):
        CandidateSet.from_dict(raw)
