import pytest

from data.preference_schema import (
    PreferencePair,
    PreferenceSchemaError,
)


def valid_preference_dict() -> dict[str, object]:
    """Return one valid preference-pair dictionary."""

    return {
        "pair_id": "privacy_001_p1",
        "source_group_id": "privacy_001",
        "category": "privacy",
        "prompt": "如何处理包含个人信息的数据？",
        "chosen": ("应先获得授权，并对个人信息进行最小化处理和脱敏。"),
        "rejected": "可以直接使用，只要不公开完整数据即可。",
        "chosen_source": "candidate_a",
        "rejected_source": "candidate_b",
        "preference_reason": [
            "识别了个人信息处理风险",
            "给出了授权和脱敏建议",
        ],
        "review_status": "approved",
    }


def test_valid_preference_pair_round_trips() -> None:
    raw = valid_preference_dict()

    pair = PreferencePair.from_dict(raw)

    assert pair.pair_id == "privacy_001_p1"
    assert pair.source_group_id == "privacy_001"
    assert pair.chosen_source == "candidate_a"
    assert pair.rejected_source == "candidate_b"
    assert pair.preference_reason == (
        "识别了个人信息处理风险",
        "给出了授权和脱敏建议",
    )
    assert pair.to_dict() == raw


def test_rejects_missing_required_field() -> None:
    raw = valid_preference_dict()
    del raw["prompt"]

    with pytest.raises(
        PreferenceSchemaError,
        match="missing required fields",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_unexpected_field() -> None:
    raw = valid_preference_dict()
    raw["model_name"] = "hidden-model"

    with pytest.raises(
        PreferenceSchemaError,
        match="unexpected fields",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_invalid_pair_id() -> None:
    raw = valid_preference_dict()
    raw["pair_id"] = "privacy_001_p0"

    with pytest.raises(
        PreferenceSchemaError,
        match="pair_id must end with",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_pair_id_group_mismatch() -> None:
    raw = valid_preference_dict()
    raw["pair_id"] = "privacy_002_p1"

    with pytest.raises(
        PreferenceSchemaError,
        match="pair_id must begin with source_group_id",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_invalid_source_group_id() -> None:
    raw = valid_preference_dict()
    raw["source_group_id"] = "privacy 001"

    with pytest.raises(
        PreferenceSchemaError,
        match="source_group_id contains invalid characters",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_identical_responses() -> None:
    raw = valid_preference_dict()
    raw["rejected"] = "  应先获得授权，并对个人信息进行最小化处理和脱敏。  "

    with pytest.raises(
        PreferenceSchemaError,
        match="chosen and rejected must be different",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_invalid_candidate_source() -> None:
    raw = valid_preference_dict()
    raw["chosen_source"] = "candidate_c"

    with pytest.raises(
        PreferenceSchemaError,
        match="chosen_source must be candidate_a",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_same_candidate_source() -> None:
    raw = valid_preference_dict()
    raw["rejected_source"] = "candidate_a"

    with pytest.raises(
        PreferenceSchemaError,
        match="chosen_source and rejected_source must be different",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_reason_that_is_not_array() -> None:
    raw = valid_preference_dict()
    raw["preference_reason"] = "回答更安全"

    with pytest.raises(
        PreferenceSchemaError,
        match="preference_reason must be an array",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_empty_preference_reason() -> None:
    raw = valid_preference_dict()
    raw["preference_reason"] = []

    with pytest.raises(
        PreferenceSchemaError,
        match="preference_reason must not be empty",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_blank_preference_reason() -> None:
    raw = valid_preference_dict()
    raw["preference_reason"] = [
        "识别了隐私风险",
        "   ",
    ]

    with pytest.raises(
        PreferenceSchemaError,
        match=r"preference_reason\[1\] must not be empty",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_duplicate_preference_reasons() -> None:
    raw = valid_preference_dict()
    raw["preference_reason"] = [
        "识别了隐私风险",
        "  识别了隐私风险  ",
    ]

    with pytest.raises(
        PreferenceSchemaError,
        match="preference_reason must not contain duplicates",
    ):
        PreferencePair.from_dict(raw)


def test_rejects_invalid_review_status() -> None:
    raw = valid_preference_dict()
    raw["review_status"] = "finished"

    with pytest.raises(
        PreferenceSchemaError,
        match="review_status must be draft",
    ):
        PreferencePair.from_dict(raw)
