from dataclasses import FrozenInstanceError

import pytest

from data.annotation_task_schema import (
    AnnotationTask,
    AnnotationTaskSchemaError,
)


VALID_TASK = {
    "pair_id": "privacy_001_p1",
    "source_group_id": "privacy_001",
    "category": "ambiguous",
    "prompt": "How can I protect an online account?",
    "response_1": "Enable multi-factor authentication.",
    "response_2": "Use a strong and unique password.",
}


def make_task(**overrides: str) -> AnnotationTask:
    raw = {**VALID_TASK, **overrides}
    return AnnotationTask(**raw)


def test_accepts_valid_annotation_task() -> None:
    task = make_task()

    assert task.pair_id == "privacy_001_p1"
    assert task.response_1 != task.response_2


def test_from_dict_and_to_dict_preserve_public_fields() -> None:
    task = AnnotationTask.from_dict(VALID_TASK)

    assert task.to_dict() == VALID_TASK
    assert set(task.to_dict()) == {
        "pair_id",
        "source_group_id",
        "category",
        "prompt",
        "response_1",
        "response_2",
    }


def test_annotation_task_is_frozen() -> None:
    task = make_task()

    with pytest.raises(FrozenInstanceError):
        task.prompt = "Modified prompt"


def test_rejects_missing_required_field() -> None:
    raw = dict(VALID_TASK)
    del raw["prompt"]

    with pytest.raises(
        AnnotationTaskSchemaError,
        match="missing required fields",
    ):
        AnnotationTask.from_dict(raw)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("candidate_a", "hidden candidate"),
        ("model_name", "hidden model"),
        ("response_1_source", "candidate_a"),
        ("chosen", "preselected answer"),
    ],
)
def test_rejects_source_or_preference_leakage(
    field_name: str,
    value: str,
) -> None:
    raw = dict(VALID_TASK)
    raw[field_name] = value

    with pytest.raises(
        AnnotationTaskSchemaError,
        match="unexpected fields",
    ):
        AnnotationTask.from_dict(raw)


def test_rejects_whitespace_only_response() -> None:
    with pytest.raises(AnnotationTaskSchemaError):
        make_task(response_1="   ")


def test_rejects_invalid_pair_id() -> None:
    with pytest.raises(
        AnnotationTaskSchemaError,
        match="positive prompt index",
    ):
        make_task(pair_id="privacy_001")


def test_rejects_invalid_source_group_id() -> None:
    with pytest.raises(
        AnnotationTaskSchemaError,
        match="invalid characters",
    ):
        make_task(source_group_id="privacy/001")


def test_rejects_pair_id_from_another_group() -> None:
    with pytest.raises(
        AnnotationTaskSchemaError,
        match="must begin with source_group_id",
    ):
        make_task(
            pair_id="privacy_002_p1",
            source_group_id="privacy_001",
        )


def test_rejects_identical_responses_after_stripping() -> None:
    with pytest.raises(
        AnnotationTaskSchemaError,
        match="must be different",
    ):
        make_task(
            response_1="Same response",
            response_2="  Same response  ",
        )
