from collections.abc import Iterable

from data.candidate_schema import CandidateSet
from data.generation_schema import GenerationProvenance
from data.provenance_verifier import (
    ProvenanceVerificationError,
    verify_candidate_provenance,
)


class DatasetVerificationError(ValueError):
    """Raised when candidate and provenance datasets do not align."""


def _index_candidates(
    records: list[CandidateSet],
) -> dict[str, CandidateSet]:
    """Validate and index candidate records by pair_id."""

    indexed: dict[str, CandidateSet] = {}
    first_seen_positions: dict[str, int] = {}

    for position, record in enumerate(records, start=1):
        if not isinstance(record, CandidateSet):
            raise DatasetVerificationError(
                f"candidate record {position} must be a CandidateSet"
            )

        first_position = first_seen_positions.get(record.pair_id)
        if first_position is not None:
            raise DatasetVerificationError(
                f"duplicate candidate pair_id "
                f"{record.pair_id!r} at position {position}; "
                f"first seen at position {first_position}"
            )

        first_seen_positions[record.pair_id] = position
        indexed[record.pair_id] = record

    return indexed


def _index_provenance(
    records: list[GenerationProvenance],
) -> dict[str, GenerationProvenance]:
    """Validate and index provenance records by pair_id."""

    indexed: dict[str, GenerationProvenance] = {}
    first_seen_positions: dict[str, int] = {}

    for position, record in enumerate(records, start=1):
        if not isinstance(record, GenerationProvenance):
            raise DatasetVerificationError(
                f"provenance record {position} must be a GenerationProvenance"
            )

        first_position = first_seen_positions.get(record.pair_id)
        if first_position is not None:
            raise DatasetVerificationError(
                f"duplicate provenance pair_id "
                f"{record.pair_id!r} at position {position}; "
                f"first seen at position {first_position}"
            )

        first_seen_positions[record.pair_id] = position
        indexed[record.pair_id] = record

    return indexed


def _format_pair_ids(pair_ids: list[str]) -> str:
    """Format pair identifiers for a verification error."""

    if not pair_ids:
        return "none"

    return ", ".join(repr(pair_id) for pair_id in pair_ids)


def verify_dataset_provenance(
    candidate_records: Iterable[CandidateSet],
    provenance_records: Iterable[GenerationProvenance],
) -> None:
    """Verify alignment and provenance of a complete dataset."""

    candidates = list(candidate_records)
    provenance = list(provenance_records)

    if not candidates:
        raise DatasetVerificationError("candidate dataset must not be empty")

    if not provenance:
        raise DatasetVerificationError("provenance dataset must not be empty")

    candidates_by_id = _index_candidates(candidates)
    provenance_by_id = _index_provenance(provenance)

    candidate_pair_ids = set(candidates_by_id)
    provenance_pair_ids = set(provenance_by_id)

    missing_provenance = sorted(candidate_pair_ids - provenance_pair_ids)
    provenance_without_candidate = sorted(provenance_pair_ids - candidate_pair_ids)

    if missing_provenance or provenance_without_candidate:
        raise DatasetVerificationError(
            "dataset pair_id mismatch: "
            f"{len(candidates)} candidate records and "
            f"{len(provenance)} provenance records; "
            "missing provenance for "
            f"{_format_pair_ids(missing_provenance)}; "
            "provenance without candidate for "
            f"{_format_pair_ids(provenance_without_candidate)}"
        )

    for candidate in candidates:
        matching_provenance = provenance_by_id[candidate.pair_id]

        try:
            verify_candidate_provenance(
                candidate,
                matching_provenance,
            )
        except ProvenanceVerificationError as error:
            raise DatasetVerificationError(
                f"pair_id {candidate.pair_id!r}: {error}"
            ) from error
