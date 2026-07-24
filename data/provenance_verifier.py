from data.candidate_schema import CandidateSet
from data.generation_schema import (
    GenerationProvenance,
    text_sha256,
)


class ProvenanceVerificationError(ValueError):
    """Raised when candidates and provenance do not correspond."""


def verify_candidate_provenance(
    candidate_set: CandidateSet,
    provenance: GenerationProvenance,
) -> None:
    """Verify that anonymous candidates match private provenance."""

    if not isinstance(candidate_set, CandidateSet):
        raise ProvenanceVerificationError("candidate_set must be a CandidateSet")

    if not isinstance(provenance, GenerationProvenance):
        raise ProvenanceVerificationError("provenance must be a GenerationProvenance")

    if candidate_set.source_group_id != provenance.source_group_id:
        raise ProvenanceVerificationError(
            "source_group_id mismatch between candidate set and provenance"
        )

    if candidate_set.pair_id != provenance.pair_id:
        raise ProvenanceVerificationError(
            "pair_id mismatch between candidate set and provenance"
        )

    actual_prompt_hash = text_sha256(candidate_set.prompt)

    if actual_prompt_hash != provenance.prompt_sha256:
        raise ProvenanceVerificationError(
            "prompt hash mismatch between candidate set and provenance"
        )

    actual_candidate_a_hash = text_sha256(candidate_set.candidate_a)

    if actual_candidate_a_hash != provenance.candidate_a.response_sha256:
        raise ProvenanceVerificationError("candidate_a response hash mismatch")

    actual_candidate_b_hash = text_sha256(candidate_set.candidate_b)

    if actual_candidate_b_hash != provenance.candidate_b.response_sha256:
        raise ProvenanceVerificationError("candidate_b response hash mismatch")
