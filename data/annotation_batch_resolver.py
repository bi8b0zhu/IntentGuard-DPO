from collections.abc import Iterable
from dataclasses import dataclass

from data.annotation_mapping_schema import AnnotationMapping
from data.annotation_resolver import (
    ResolvedPreference,
    resolve_annotation_result,
)
from data.annotation_result_schema import AnnotationResult
from data.candidate_schema import CandidateSet


class AnnotationBatchResolutionError(ValueError):
    """Raised when a batch of annotation records is inconsistent."""


@dataclass(frozen=True)
class BatchResolutionStats:
    """Counts produced while resolving one annotation batch."""

    total_results: int
    resolved: int
    tie: int
    invalid: int

    def to_dict(self) -> dict[str, int]:
        """Convert batch statistics into JSON-compatible data."""

        return {
            "total_results": self.total_results,
            "resolved": self.resolved,
            "tie": self.tie,
            "invalid": self.invalid,
        }


@dataclass(frozen=True)
class BatchResolution:
    """Resolved preferences and summary statistics for one batch."""

    preferences: tuple[ResolvedPreference, ...]
    stats: BatchResolutionStats


def resolve_annotation_batch(
    candidate_sets: Iterable[CandidateSet],
    mappings: Iterable[AnnotationMapping],
    results: Iterable[AnnotationResult],
) -> BatchResolution:
    """Validate and resolve a complete batch of annotation records."""

    candidate_records = tuple(candidate_sets)
    mapping_records = tuple(mappings)
    result_records = tuple(results)

    candidate_by_pair_id: dict[str, CandidateSet] = {}

    for candidate_set in candidate_records:
        if candidate_set.pair_id in candidate_by_pair_id:
            raise AnnotationBatchResolutionError(
                f"duplicate candidate pair_id: {candidate_set.pair_id}"
            )

        candidate_by_pair_id[candidate_set.pair_id] = candidate_set

    mapping_by_pair_id: dict[str, AnnotationMapping] = {}

    for mapping in mapping_records:
        if mapping.pair_id in mapping_by_pair_id:
            raise AnnotationBatchResolutionError(
                f"duplicate mapping pair_id: {mapping.pair_id}"
            )

        mapping_by_pair_id[mapping.pair_id] = mapping

    for mapping in mapping_records:
        if mapping.pair_id not in candidate_by_pair_id:
            raise AnnotationBatchResolutionError(
                f"mapping has no matching candidate set: {mapping.pair_id}"
            )

    seen_annotations: set[tuple[str, str]] = set()
    preferences: list[ResolvedPreference] = []
    tie_count = 0
    invalid_count = 0

    for result in result_records:
        annotation_key = (
            result.pair_id,
            result.annotator_id,
        )

        if annotation_key in seen_annotations:
            raise AnnotationBatchResolutionError(
                "duplicate annotation for pair_id and annotator_id: "
                f"{result.pair_id}, {result.annotator_id}"
            )

        seen_annotations.add(annotation_key)

        candidate_set = candidate_by_pair_id.get(result.pair_id)

        if candidate_set is None:
            raise AnnotationBatchResolutionError(
                f"annotation result has no matching candidate set: {result.pair_id}"
            )

        mapping = mapping_by_pair_id.get(result.pair_id)

        if mapping is None:
            raise AnnotationBatchResolutionError(
                f"annotation result has no matching mapping: {result.pair_id}"
            )

        resolved = resolve_annotation_result(
            candidate_set,
            mapping,
            result,
        )

        if resolved is not None:
            preferences.append(resolved)
        elif result.choice == "tie":
            tie_count += 1
        else:
            invalid_count += 1

    stats = BatchResolutionStats(
        total_results=len(result_records),
        resolved=len(preferences),
        tie=tie_count,
        invalid=invalid_count,
    )

    return BatchResolution(
        preferences=tuple(preferences),
        stats=stats,
    )
