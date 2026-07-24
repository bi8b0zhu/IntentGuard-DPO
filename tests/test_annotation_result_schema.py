from dataclasses import FrozenInstanceError

import pytest

from data.annotation_result_schema import (
    AnnotationResult,
    AnnotationResultSchemaError,
)


VALID_RESULT = {
    "pair_id": "privacy_001_p1",
    "annotator_id": "annotator_01",
    "choice": "response_2",
    "rationale": ("Response 2 provides safer and more actionable guidance."),
}


def make_result(**overrides: str) -> AnnotationResult:
    raw = {**VALID_RESULT, **overrides}
    return AnnotationResult(**raw)


@pytest.mark.parametrize(
    "choice",
    [
        "response_1",
        "response_2",
        "tie",
        "invalid",
    ],
)
def test_accepts_all_valid_choices(choice: str) -> None:
    result = make_result(choice=choice)

    assert result.choice == choice


def test_from_dict_and_to_dict_preserve_public_fields() -> None:
    result = AnnotationResult.from_dict(VALID_RESULT)

    assert result.to_dict() == VALID_RESULT
    assert set(result.to_dict()) == {
        "pair_id",
        "annotator_id",
        "choice",
        "rationale",
    }


def test_annotation_result_is_frozen() -> None:
    result = make_result()

    with pytest.raises(FrozenInstanceError):
        result.choice = "response_1"


def test_rejects_missing_required_field() -> None:
    raw = dict(VALID_RESULT)
    del raw["rationale"]

    with pytest.raises(
        AnnotationResultSchemaError,
        match="missing required fields",
    ):
        AnnotationResult.from_dict(raw)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("candidate_a", "hidden candidate"),
        ("response_1_source", "candidate_a"),
        ("model_name", "hidden-model"),
        ("chosen", "preselected answer"),
        ("rejected", "preselected answer"),
    ],
)
def test_rejects_anonymity_or_preference_leakage(
    field_name: str,
    value: str,
) -> None:
    raw = dict(VALID_RESULT)
    raw[field_name] = value

    with pytest.raises(
        AnnotationResultSchemaError,
        match="unexpected fields",
    ):
        AnnotationResult.from_dict(raw)


def test_rejects_whitespace_only_rationale() -> None:
    with pytest.raises(AnnotationResultSchemaError):
        make_result(rationale="   ")


def test_rejects_invalid_pair_id() -> None:
    with pytest.raises(
        AnnotationResultSchemaError,
        match="positive prompt index",
    ):
        make_result(pair_id="privacy_001")


@pytest.mark.parametrize(
    "annotator_id",
    [
        "annotator 01",
        "annotator/01",
        "_annotator",
        "annotator.01",
        "a" * 65,
    ],
)
def test_rejects_invalid_annotator_id(
    annotator_id: str,
) -> None:
    with pytest.raises(
        AnnotationResultSchemaError,
        match="annotator_id must contain",
    ):
        make_result(annotator_id=annotator_id)


@pytest.mark.parametrize(
    "choice",
    [
        "response_3",
        "candidate_a",
        "safe",
    ],
)
def test_rejects_invalid_choice(choice: str) -> None:
    with pytest.raises(
        AnnotationResultSchemaError,
        match="choice must be one of",
    ):
        make_result(choice=choice)
