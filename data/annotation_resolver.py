from dataclasses import dataclass

from data.annotation_mapping_schema import AnnotationMapping
from data.annotation_result_schema import AnnotationResult
from data.candidate_schema import CandidateSet


class AnnotationResolutionError(ValueError):
    """Raised when annotation records cannot be safely resolved."""


@dataclass(frozen=True)
class ResolvedPreference:
    """A trainable preference reconstructed from anonymous annotation."""

    pair_id: str
    source_group_id: str
    category: str
    prompt: str
    chosen: str
    rejected: str
    annotator_id: str
    rationale: str

    def to_dict(self) -> dict[str, str]:
        """Convert the resolved preference into JSON-compatible data."""

        return {
            "pair_id": self.pair_id,
            "source_group_id": self.source_group_id,
            "category": self.category,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "annotator_id": self.annotator_id,
            "rationale": self.rationale,
        }


def resolve_annotation_result(
    candidate_set: CandidateSet,
    mapping: AnnotationMapping,
    result: AnnotationResult,
) -> ResolvedPreference | None:
    """Resolve one anonymous annotation into a trainable preference."""

    pair_ids = {
        candidate_set.pair_id,
        mapping.pair_id,
        result.pair_id,
    }

    if len(pair_ids) != 1:
        raise AnnotationResolutionError(
            "candidate set, mapping, and result must have the same pair_id"
        )

    if result.choice in {"tie", "invalid"}:
        return None

    source_to_response = {
        "candidate_a": candidate_set.candidate_a,
        "candidate_b": candidate_set.candidate_b,
    }

    if result.choice == "response_1":
        chosen_source = mapping.response_1_source
        rejected_source = mapping.response_2_source
    else:
        chosen_source = mapping.response_2_source
        rejected_source = mapping.response_1_source

    chosen = source_to_response[chosen_source]
    rejected = source_to_response[rejected_source]

    if chosen == rejected:
        raise AnnotationResolutionError(
            "resolved chosen and rejected responses must be different"
        )

    return ResolvedPreference(
        pair_id=candidate_set.pair_id,
        source_group_id=candidate_set.source_group_id,
        category=candidate_set.category,
        prompt=candidate_set.prompt,
        chosen=chosen,
        rejected=rejected,
        annotator_id=result.annotator_id,
        rationale=result.rationale,
    )
