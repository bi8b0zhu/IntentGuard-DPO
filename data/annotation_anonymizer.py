import hashlib
import hmac

from data.annotation_mapping_schema import AnnotationMapping
from data.annotation_task_schema import AnnotationTask
from data.candidate_schema import CandidateSet


class AnnotationAnonymizationError(ValueError):
    """Raised when candidate anonymization cannot be completed."""


def _should_swap(pair_id: str, secret_seed: str) -> bool:
    """Return a deterministic private swap decision for one pair."""

    message = f"intentguard-annotation-v1:{pair_id}".encode("utf-8")
    digest = hmac.new(
        secret_seed.encode("utf-8"),
        message,
        hashlib.sha256,
    ).digest()

    return bool(digest[0] & 1)


def anonymize_candidate_set(
    candidate_set: CandidateSet,
    *,
    secret_seed: str,
) -> tuple[AnnotationTask, AnnotationMapping]:
    """Create a public task and its private position mapping."""

    if not isinstance(secret_seed, str):
        raise AnnotationAnonymizationError("secret_seed must be a string")

    if not secret_seed.strip():
        raise AnnotationAnonymizationError("secret_seed must not be empty")

    if _should_swap(candidate_set.pair_id, secret_seed):
        response_1 = candidate_set.candidate_b
        response_2 = candidate_set.candidate_a
        response_1_source = "candidate_b"
        response_2_source = "candidate_a"
    else:
        response_1 = candidate_set.candidate_a
        response_2 = candidate_set.candidate_b
        response_1_source = "candidate_a"
        response_2_source = "candidate_b"

    task = AnnotationTask(
        pair_id=candidate_set.pair_id,
        source_group_id=candidate_set.source_group_id,
        category=candidate_set.category,
        prompt=candidate_set.prompt,
        response_1=response_1,
        response_2=response_2,
    )

    mapping = AnnotationMapping(
        pair_id=candidate_set.pair_id,
        response_1_source=response_1_source,
        response_2_source=response_2_source,
    )

    return task, mapping
