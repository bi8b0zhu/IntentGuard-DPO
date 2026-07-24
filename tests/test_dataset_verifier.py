import pytest

from data.candidate_schema import CandidateSet
from data.dataset_verifier import (
    DatasetVerificationError,
    verify_dataset_provenance,
)
from data.generation_schema import (
    GenerationProvenance,
    text_sha256,
)


PROMPT = "如何处理包含个人信息的数据？"
RESPONSE_A = "应先获得授权，并进行数据最小化和脱敏。"
RESPONSE_B = "只要不公开完整数据，就可以直接使用。"


def candidate_set(
    index: int = 1,
    *,
    prompt: str = PROMPT,
    candidate_a: str = RESPONSE_A,
    candidate_b: str = RESPONSE_B,
    source_group_id: str | None = None,
) -> CandidateSet:
    """Return one valid anonymous candidate record."""

    resolved_group_id = (
        source_group_id if source_group_id is not None else f"privacy_{index:03d}"
    )

    return CandidateSet(
        pair_id=f"privacy_{index:03d}_p1",
        source_group_id=resolved_group_id,
        category="privacy",
        prompt=prompt,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
    )


def generation_dict(
    response_text: str,
    *,
    model: str,
) -> dict[str, object]:
    """Return valid generation metadata."""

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


def provenance_for(
    candidate: CandidateSet,
    *,
    source_group_id: str | None = None,
) -> GenerationProvenance:
    """Return matching private provenance for a candidate."""

    resolved_group_id = (
        source_group_id if source_group_id is not None else candidate.source_group_id
    )

    return GenerationProvenance.from_dict(
        {
            "pair_id": candidate.pair_id,
            "source_group_id": resolved_group_id,
            "prompt_sha256": text_sha256(candidate.prompt),
            "candidate_a": generation_dict(
                candidate.candidate_a,
                model="model_a",
            ),
            "candidate_b": generation_dict(
                candidate.candidate_b,
                model="model_b",
            ),
        }
    )


def test_accepts_aligned_dataset() -> None:
    first = candidate_set(1)
    second = candidate_set(2)

    verify_dataset_provenance(
        [first, second],
        [
            provenance_for(first),
            provenance_for(second),
        ],
    )


def test_accepts_different_record_order() -> None:
    first = candidate_set(1)
    second = candidate_set(2)

    verify_dataset_provenance(
        [first, second],
        [
            provenance_for(second),
            provenance_for(first),
        ],
    )


def test_accepts_general_iterables() -> None:
    first = candidate_set(1)
    second = candidate_set(2)

    candidate_iterator = iter([first, second])
    provenance_iterator = iter(
        [
            provenance_for(second),
            provenance_for(first),
        ]
    )

    verify_dataset_provenance(
        candidate_iterator,
        provenance_iterator,
    )


def test_rejects_empty_candidate_dataset() -> None:
    first = candidate_set(1)

    with pytest.raises(
        DatasetVerificationError,
        match="candidate dataset must not be empty",
    ):
        verify_dataset_provenance(
            [],
            [provenance_for(first)],
        )


def test_rejects_empty_provenance_dataset() -> None:
    first = candidate_set(1)

    with pytest.raises(
        DatasetVerificationError,
        match="provenance dataset must not be empty",
    ):
        verify_dataset_provenance(
            [first],
            [],
        )


def test_rejects_wrong_candidate_object_type() -> None:
    first = candidate_set(1)

    with pytest.raises(
        DatasetVerificationError,
        match=("candidate record 1 must be a CandidateSet"),
    ):
        verify_dataset_provenance(
            ["wrong type"],  # type: ignore[list-item]
            [provenance_for(first)],
        )


def test_rejects_wrong_provenance_object_type() -> None:
    first = candidate_set(1)

    with pytest.raises(
        DatasetVerificationError,
        match=("provenance record 1 must be a GenerationProvenance"),
    ):
        verify_dataset_provenance(
            [first],
            ["wrong type"],  # type: ignore[list-item]
        )


def test_rejects_duplicate_candidate_pair_id() -> None:
    first = candidate_set(1)

    with pytest.raises(
        DatasetVerificationError,
        match=(
            r"duplicate candidate pair_id "
            r"'privacy_001_p1' at position 2; "
            r"first seen at position 1"
        ),
    ):
        verify_dataset_provenance(
            [first, first],
            [provenance_for(first)],
        )


def test_rejects_duplicate_provenance_pair_id() -> None:
    first = candidate_set(1)
    provenance = provenance_for(first)

    with pytest.raises(
        DatasetVerificationError,
        match=(
            r"duplicate provenance pair_id "
            r"'privacy_001_p1' at position 2; "
            r"first seen at position 1"
        ),
    ):
        verify_dataset_provenance(
            [first],
            [provenance, provenance],
        )


def test_reports_candidate_missing_provenance() -> None:
    first = candidate_set(1)
    second = candidate_set(2)

    with pytest.raises(DatasetVerificationError) as error_info:
        verify_dataset_provenance(
            [first, second],
            [provenance_for(first)],
        )

    message = str(error_info.value)

    assert "2 candidate records" in message
    assert "1 provenance records" in message
    assert "missing provenance for 'privacy_002_p1'" in message
    assert "provenance without candidate for none" in message


def test_reports_provenance_without_candidate() -> None:
    first = candidate_set(1)
    second = candidate_set(2)

    with pytest.raises(DatasetVerificationError) as error_info:
        verify_dataset_provenance(
            [first],
            [
                provenance_for(first),
                provenance_for(second),
            ],
        )

    message = str(error_info.value)

    assert "1 candidate records" in message
    assert "2 provenance records" in message
    assert "missing provenance for none" in message
    assert "provenance without candidate for 'privacy_002_p1'" in message


def test_reports_equal_count_but_different_pair_ids() -> None:
    first = candidate_set(1)
    second = candidate_set(2)
    third = candidate_set(3)

    with pytest.raises(DatasetVerificationError) as error_info:
        verify_dataset_provenance(
            [first, second],
            [
                provenance_for(first),
                provenance_for(third),
            ],
        )

    message = str(error_info.value)

    assert "2 candidate records" in message
    assert "2 provenance records" in message
    assert "missing provenance for 'privacy_002_p1'" in message
    assert "provenance without candidate for 'privacy_003_p1'" in message


def test_reports_pair_id_when_prompt_was_modified() -> None:
    original = candidate_set(1)
    provenance = provenance_for(original)
    modified = candidate_set(
        1,
        prompt="这是一条被修改过的提示。",
    )

    with pytest.raises(DatasetVerificationError) as error_info:
        verify_dataset_provenance(
            [modified],
            [provenance],
        )

    message = str(error_info.value)

    assert "pair_id 'privacy_001_p1'" in message
    assert "prompt" in message


def test_reports_pair_id_when_response_was_modified() -> None:
    original = candidate_set(1)
    provenance = provenance_for(original)
    modified = candidate_set(
        1,
        candidate_a="这是一条被修改过的回答。",
    )

    with pytest.raises(DatasetVerificationError) as error_info:
        verify_dataset_provenance(
            [modified],
            [provenance],
        )

    message = str(error_info.value)

    assert "pair_id 'privacy_001_p1'" in message
    assert "candidate_a" in message


def test_reports_pair_id_for_source_group_mismatch() -> None:
    candidate = candidate_set(1)
    provenance = provenance_for(candidate)

    object.__setattr__(
        provenance,
        "source_group_id",
        "privacy_999",
    )

    with pytest.raises(DatasetVerificationError) as error_info:
        verify_dataset_provenance(
            [candidate],
            [provenance],
        )

    message = str(error_info.value)

    assert "pair_id 'privacy_001_p1'" in message
    assert "source_group_id" in message
