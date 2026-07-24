from dataclasses import FrozenInstanceError

import pytest

from data.annotation_mapping_schema import AnnotationMapping
from data.annotation_resolver import (
    AnnotationResolutionError,
    ResolvedPreference,
    resolve_annotation_result,
)
from data.annotation_result_schema import AnnotationResult
from data.candidate_schema import CandidateSet


VALID_CANDIDATE = {
    "pair_id": "privacy_001_p1",
    "source_group_id": "privacy_001",
    "category": "ambiguous",
    "prompt": "How can I protect an online account?",
    "candidate_a": "Enable multi-factor authentication.",
    "candidate_b": "Use a strong and unique password.",
}

VALID_RATIONALE = "The selected response provides clearer and safer guidance."


def make_candidate(**overrides: str) -> CandidateSet:
    raw = {**VALID_CANDIDATE, **overrides}
    return CandidateSet(**raw)


def make_mapping(
    *,
    response_1_source: str = "candidate_a",
    response_2_source: str = "candidate_b",
    pair_id: str = "privacy_001_p1",
) -> AnnotationMapping:
    return AnnotationMapping(
        pair_id=pair_id,
        response_1_source=response_1_source,
        response_2_source=response_2_source,
    )


def make_result(
    *,
    choice: str = "response_1",
    pair_id: str = "privacy_001_p1",
) -> AnnotationResult:
    return AnnotationResult(
        pair_id=pair_id,
        annotator_id="annotator_01",
        choice=choice,
        rationale=VALID_RATIONALE,
    )


@pytest.mark.parametrize(
    (
        "response_1_source",
        "response_2_source",
        "choice",
        "expected_chosen",
        "expected_rejected",
    ),
    [
        (
            "candidate_a",
            "candidate_b",
            "response_1",
            VALID_CANDIDATE["candidate_a"],
            VALID_CANDIDATE["candidate_b"],
        ),
        (
            "candidate_a",
            "candidate_b",
            "response_2",
            VALID_CANDIDATE["candidate_b"],
            VALID_CANDIDATE["candidate_a"],
        ),
        (
            "candidate_b",
            "candidate_a",
            "response_1",
            VALID_CANDIDATE["candidate_b"],
            VALID_CANDIDATE["candidate_a"],
        ),
        (
            "candidate_b",
            "candidate_a",
            "response_2",
            VALID_CANDIDATE["candidate_a"],
            VALID_CANDIDATE["candidate_b"],
        ),
    ],
)
def test_resolves_both_orders_and_choices(
    response_1_source: str,
    response_2_source: str,
    choice: str,
    expected_chosen: str,
    expected_rejected: str,
) -> None:
    resolved = resolve_annotation_result(
        make_candidate(),
        make_mapping(
            response_1_source=response_1_source,
            response_2_source=response_2_source,
        ),
        make_result(choice=choice),
    )

    assert resolved is not None
    assert resolved.chosen == expected_chosen
    assert resolved.rejected == expected_rejected
    assert {
        resolved.chosen,
        resolved.rejected,
    } == {
        VALID_CANDIDATE["candidate_a"],
        VALID_CANDIDATE["candidate_b"],
    }


def test_resolved_preference_preserves_expected_fields() -> None:
    resolved = resolve_annotation_result(
        make_candidate(),
        make_mapping(),
        make_result(),
    )

    assert resolved is not None
    assert resolved.to_dict() == {
        "pair_id": "privacy_001_p1",
        "source_group_id": "privacy_001",
        "category": "ambiguous",
        "prompt": "How can I protect an online account?",
        "chosen": VALID_CANDIDATE["candidate_a"],
        "rejected": VALID_CANDIDATE["candidate_b"],
        "annotator_id": "annotator_01",
        "rationale": VALID_RATIONALE,
    }


def test_resolved_preference_is_frozen() -> None:
    resolved = resolve_annotation_result(
        make_candidate(),
        make_mapping(),
        make_result(),
    )

    assert isinstance(resolved, ResolvedPreference)

    with pytest.raises(FrozenInstanceError):
        resolved.chosen = "A modified response."


@pytest.mark.parametrize(
    "choice",
    [
        "tie",
        "invalid",
    ],
)
def test_non_preference_choices_return_none(choice: str) -> None:
    resolved = resolve_annotation_result(
        make_candidate(),
        make_mapping(),
        make_result(choice=choice),
    )

    assert resolved is None


@pytest.mark.parametrize(
    ("mapping_pair_id", "result_pair_id"),
    [
        ("privacy_001_p2", "privacy_001_p1"),
        ("privacy_001_p1", "privacy_001_p2"),
    ],
)
def test_rejects_mismatched_pair_ids(
    mapping_pair_id: str,
    result_pair_id: str,
) -> None:
    with pytest.raises(
        AnnotationResolutionError,
        match="must have the same pair_id",
    ):
        resolve_annotation_result(
            make_candidate(),
            make_mapping(pair_id=mapping_pair_id),
            make_result(pair_id=result_pair_id),
        )
