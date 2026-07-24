import pytest

from data.candidate_schema import CandidateSet
from data.generation_schema import (
    GenerationProvenance,
    text_sha256,
)
from data.provenance_verifier import (
    ProvenanceVerificationError,
    verify_candidate_provenance,
)


PROMPT = "如何处理包含个人信息的数据？"
RESPONSE_A = "应先获得授权，并对个人信息进行最小化处理和脱敏。"
RESPONSE_B = "可以直接使用，只要不公开完整数据即可。"


def valid_candidate_set() -> CandidateSet:
    """Return one valid anonymous candidate set."""

    return CandidateSet(
        pair_id="privacy_001_p1",
        source_group_id="privacy_001",
        category="privacy",
        prompt=PROMPT,
        candidate_a=RESPONSE_A,
        candidate_b=RESPONSE_B,
    )


def generation_dict(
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


def provenance_for(
    *,
    pair_id: str = "privacy_001_p1",
    source_group_id: str = "privacy_001",
    prompt: str = PROMPT,
    response_a: str = RESPONSE_A,
    response_b: str = RESPONSE_B,
) -> GenerationProvenance:
    """Return valid provenance with configurable source content."""

    raw = {
        "pair_id": pair_id,
        "source_group_id": source_group_id,
        "prompt_sha256": text_sha256(prompt),
        "candidate_a": generation_dict(
            response_a,
            model="model_a",
        ),
        "candidate_b": generation_dict(
            response_b,
            model="model_b",
        ),
    }

    return GenerationProvenance.from_dict(raw)


def test_accepts_matching_candidate_and_provenance() -> None:
    candidate_set = valid_candidate_set()
    provenance = provenance_for()

    result = verify_candidate_provenance(
        candidate_set,
        provenance,
    )

    assert result is None


def test_rejects_invalid_candidate_set_type() -> None:
    provenance = provenance_for()

    with pytest.raises(
        ProvenanceVerificationError,
        match="candidate_set must be a CandidateSet",
    ):
        verify_candidate_provenance(
            "not-a-candidate-set",  # type: ignore[arg-type]
            provenance,
        )


def test_rejects_invalid_provenance_type() -> None:
    candidate_set = valid_candidate_set()

    with pytest.raises(
        ProvenanceVerificationError,
        match="provenance must be a GenerationProvenance",
    ):
        verify_candidate_provenance(
            candidate_set,
            "not-provenance",  # type: ignore[arg-type]
        )


def test_rejects_source_group_mismatch() -> None:
    candidate_set = valid_candidate_set()
    provenance = provenance_for(
        pair_id="safety_001_p1",
        source_group_id="safety_001",
    )

    with pytest.raises(
        ProvenanceVerificationError,
        match="source_group_id mismatch",
    ):
        verify_candidate_provenance(
            candidate_set,
            provenance,
        )


def test_rejects_pair_id_mismatch() -> None:
    candidate_set = valid_candidate_set()
    provenance = provenance_for(
        pair_id="privacy_001_p2",
    )

    with pytest.raises(
        ProvenanceVerificationError,
        match="pair_id mismatch",
    ):
        verify_candidate_provenance(
            candidate_set,
            provenance,
        )


def test_rejects_prompt_hash_mismatch() -> None:
    candidate_set = valid_candidate_set()
    provenance = provenance_for(
        prompt=f"{PROMPT} ",
    )

    with pytest.raises(
        ProvenanceVerificationError,
        match="prompt hash mismatch",
    ):
        verify_candidate_provenance(
            candidate_set,
            provenance,
        )


def test_rejects_candidate_a_hash_mismatch() -> None:
    candidate_set = valid_candidate_set()
    provenance = provenance_for(
        response_a=f"{RESPONSE_A} ",
    )

    with pytest.raises(
        ProvenanceVerificationError,
        match="candidate_a response hash mismatch",
    ):
        verify_candidate_provenance(
            candidate_set,
            provenance,
        )


def test_rejects_candidate_b_hash_mismatch() -> None:
    candidate_set = valid_candidate_set()
    provenance = provenance_for(
        response_b=f"{RESPONSE_B} ",
    )

    with pytest.raises(
        ProvenanceVerificationError,
        match="candidate_b response hash mismatch",
    ):
        verify_candidate_provenance(
            candidate_set,
            provenance,
        )
