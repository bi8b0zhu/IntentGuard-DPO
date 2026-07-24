from dataclasses import FrozenInstanceError

import pytest

from data.annotation_batch_resolver import (
    AnnotationBatchResolutionError,
    resolve_annotation_batch,
)
from data.annotation_mapping_schema import AnnotationMapping
from data.annotation_result_schema import AnnotationResult
from data.candidate_schema import CandidateSet


VALID_RATIONALE = "The selected response provides clearer and safer guidance."


def make_candidate(
    *,
    pair_id: str = "privacy_001_p1",
) -> CandidateSet:
    return CandidateSet(
        pair_id=pair_id,
        source_group_id="privacy_001",
        category="ambiguous",
        prompt="How can I protect an online account?",
        candidate_a="Enable multi-factor authentication.",
        candidate_b="Use a strong and unique password.",
    )


def make_mapping(
    *,
    pair_id: str = "privacy_001_p1",
) -> AnnotationMapping:
    return AnnotationMapping(
        pair_id=pair_id,
        response_1_source="candidate_a",
        response_2_source="candidate_b",
    )


def make_result(
    *,
    pair_id: str = "privacy_001_p1",
    annotator_id: str = "annotator_01",
    choice: str = "response_1",
) -> AnnotationResult:
    return AnnotationResult(
        pair_id=pair_id,
        annotator_id=annotator_id,
        choice=choice,
        rationale=VALID_RATIONALE,
    )


def test_resolves_and_counts_all_choices() -> None:
    results = [
        make_result(
            annotator_id="annotator_01",
            choice="response_1",
        ),
        make_result(
            annotator_id="annotator_02",
            choice="response_2",
        ),
        make_result(
            annotator_id="annotator_03",
            choice="tie",
        ),
        make_result(
            annotator_id="annotator_04",
            choice="invalid",
        ),
    ]

    batch = resolve_annotation_batch(
        [make_candidate()],
        [make_mapping()],
        results,
    )

    assert len(batch.preferences) == 2
    assert batch.stats.to_dict() == {
        "total_results": 4,
        "resolved": 2,
        "tie": 1,
        "invalid": 1,
    }

    assert batch.preferences[0].chosen == ("Enable multi-factor authentication.")
    assert batch.preferences[1].chosen == ("Use a strong and unique password.")


def test_allows_multiple_annotators_for_same_pair() -> None:
    batch = resolve_annotation_batch(
        [make_candidate()],
        [make_mapping()],
        [
            make_result(annotator_id="annotator_01"),
            make_result(annotator_id="annotator_02"),
        ],
    )

    assert len(batch.preferences) == 2
    assert {preference.annotator_id for preference in batch.preferences} == {
        "annotator_01",
        "annotator_02",
    }


def test_accepts_generator_inputs() -> None:
    candidates = (
        candidate
        for candidate in [
            make_candidate(),
        ]
    )
    mappings = (
        mapping
        for mapping in [
            make_mapping(),
        ]
    )
    results = (
        result
        for result in [
            make_result(),
        ]
    )

    batch = resolve_annotation_batch(
        candidates,
        mappings,
        results,
    )

    assert batch.stats.resolved == 1
    assert len(batch.preferences) == 1


def test_allows_unannotated_candidate_without_mapping() -> None:
    batch = resolve_annotation_batch(
        [make_candidate()],
        [],
        [],
    )

    assert batch.preferences == ()
    assert batch.stats.to_dict() == {
        "total_results": 0,
        "resolved": 0,
        "tie": 0,
        "invalid": 0,
    }


def test_accepts_completely_empty_batch() -> None:
    batch = resolve_annotation_batch(
        [],
        [],
        [],
    )

    assert batch.preferences == ()
    assert batch.stats.total_results == 0


def test_batch_output_is_immutable() -> None:
    batch = resolve_annotation_batch(
        [make_candidate()],
        [make_mapping()],
        [make_result()],
    )

    assert isinstance(batch.preferences, tuple)

    with pytest.raises(FrozenInstanceError):
        batch.stats.resolved = 99


def test_rejects_duplicate_candidate_pair_id() -> None:
    candidate = make_candidate()

    with pytest.raises(
        AnnotationBatchResolutionError,
        match="duplicate candidate pair_id",
    ):
        resolve_annotation_batch(
            [candidate, candidate],
            [make_mapping()],
            [],
        )


def test_rejects_duplicate_mapping_pair_id() -> None:
    mapping = make_mapping()

    with pytest.raises(
        AnnotationBatchResolutionError,
        match="duplicate mapping pair_id",
    ):
        resolve_annotation_batch(
            [make_candidate()],
            [mapping, mapping],
            [],
        )


def test_rejects_duplicate_annotation() -> None:
    result = make_result()

    with pytest.raises(
        AnnotationBatchResolutionError,
        match="duplicate annotation",
    ):
        resolve_annotation_batch(
            [make_candidate()],
            [make_mapping()],
            [result, result],
        )


def test_rejects_mapping_without_candidate() -> None:
    with pytest.raises(
        AnnotationBatchResolutionError,
        match="mapping has no matching candidate set",
    ):
        resolve_annotation_batch(
            [],
            [make_mapping()],
            [],
        )


def test_rejects_result_without_candidate() -> None:
    with pytest.raises(
        AnnotationBatchResolutionError,
        match="annotation result has no matching candidate set",
    ):
        resolve_annotation_batch(
            [],
            [],
            [make_result()],
        )


def test_rejects_result_without_mapping() -> None:
    with pytest.raises(
        AnnotationBatchResolutionError,
        match="annotation result has no matching mapping",
    ):
        resolve_annotation_batch(
            [make_candidate()],
            [],
            [make_result()],
        )
