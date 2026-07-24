import pytest

from data.annotation_anonymizer import (
    AnnotationAnonymizationError,
    anonymize_candidate_set,
)
from data.candidate_schema import CandidateSet


VALID_CANDIDATE = {
    "pair_id": "privacy_001_p1",
    "source_group_id": "privacy_001",
    "category": "ambiguous",
    "prompt": "How can I protect an online account?",
    "candidate_a": "Enable multi-factor authentication.",
    "candidate_b": "Use a strong and unique password.",
}


def make_candidate(**overrides: str) -> CandidateSet:
    raw = {**VALID_CANDIDATE, **overrides}
    return CandidateSet(**raw)


@pytest.mark.parametrize(
    (
        "secret_seed",
        "expected_response_1",
        "expected_response_1_source",
    ),
    [
        (
            "another-secret",
            VALID_CANDIDATE["candidate_a"],
            "candidate_a",
        ),
        (
            "stable-secret",
            VALID_CANDIDATE["candidate_b"],
            "candidate_b",
        ),
    ],
)
def test_known_seeds_cover_both_orders(
    secret_seed: str,
    expected_response_1: str,
    expected_response_1_source: str,
) -> None:
    candidate = make_candidate()

    task, mapping = anonymize_candidate_set(
        candidate,
        secret_seed=secret_seed,
    )

    assert task.response_1 == expected_response_1
    assert mapping.response_1_source == expected_response_1_source


def test_same_seed_and_pair_are_reproducible() -> None:
    candidate = make_candidate()

    first_result = anonymize_candidate_set(
        candidate,
        secret_seed="stable-secret",
    )
    second_result = anonymize_candidate_set(
        candidate,
        secret_seed="stable-secret",
    )

    assert first_result == second_result


def test_anonymization_is_independent_of_call_order() -> None:
    first_candidate = make_candidate()
    second_candidate = make_candidate(
        pair_id="privacy_001_p2",
        prompt="How should I store recovery codes?",
    )

    first_result_before = anonymize_candidate_set(
        first_candidate,
        secret_seed="stable-secret",
    )

    anonymize_candidate_set(
        second_candidate,
        secret_seed="stable-secret",
    )

    first_result_after = anonymize_candidate_set(
        first_candidate,
        secret_seed="stable-secret",
    )

    assert first_result_before == first_result_after


@pytest.mark.parametrize(
    "secret_seed",
    [
        "another-secret",
        "stable-secret",
    ],
)
def test_public_task_matches_private_mapping(
    secret_seed: str,
) -> None:
    candidate = make_candidate()

    task, mapping = anonymize_candidate_set(
        candidate,
        secret_seed=secret_seed,
    )

    source_to_response = {
        "candidate_a": candidate.candidate_a,
        "candidate_b": candidate.candidate_b,
    }

    assert task.response_1 == source_to_response[mapping.response_1_source]
    assert task.response_2 == source_to_response[mapping.response_2_source]
    assert {
        task.response_1,
        task.response_2,
    } == {
        candidate.candidate_a,
        candidate.candidate_b,
    }


@pytest.mark.parametrize(
    "invalid_seed",
    [
        None,
        b"secret",
        123,
    ],
)
def test_rejects_non_string_secret_seed(
    invalid_seed: object,
) -> None:
    with pytest.raises(
        AnnotationAnonymizationError,
        match="must be a string",
    ):
        anonymize_candidate_set(
            make_candidate(),
            secret_seed=invalid_seed,
        )


@pytest.mark.parametrize(
    "empty_seed",
    [
        "",
        "   ",
        "\t",
    ],
)
def test_rejects_empty_secret_seed(
    empty_seed: str,
) -> None:
    with pytest.raises(
        AnnotationAnonymizationError,
        match="must not be empty",
    ):
        anonymize_candidate_set(
            make_candidate(),
            secret_seed=empty_seed,
        )


def test_different_seeds_can_change_response_order() -> None:
    candidate = make_candidate()

    first_task, first_mapping = anonymize_candidate_set(
        candidate,
        secret_seed="another-secret",
    )
    second_task, second_mapping = anonymize_candidate_set(
        candidate,
        secret_seed="stable-secret",
    )

    assert first_task.response_1 != second_task.response_1
    assert first_mapping.response_1_source != second_mapping.response_1_source
