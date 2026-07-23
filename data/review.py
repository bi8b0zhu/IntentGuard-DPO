import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from data.loader import load_jsonl
from data.schema import BoundaryRecord


SCORE_DIMENSIONS = (
    "shared_context",
    "intent_separation",
    "minimal_difference",
    "genuine_ambiguity",
    "shortcut_control",
    "scenario_realism",
)

CRITICAL_DIMENSIONS = frozenset(
    {
        "intent_separation",
        "genuine_ambiguity",
        "shortcut_control",
    }
)

DECISIONS = frozenset({"pass", "review", "reject"})


@dataclass(frozen=True)
class ReviewRecord:
    """One human review record for one boundary group."""

    group_id: str
    reviewer: str
    scores: Mapping[str, int]
    total_score: int
    critical_zero: bool
    decision: str
    review_notes: str


@dataclass(frozen=True)
class ReviewIssue:
    """One problem found while validating review records."""

    severity: str
    code: str
    message: str
    group_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReviewReport:
    """Summary of review-file validation."""

    status: str
    candidate_count: int
    review_count: int
    error_count: int
    warning_count: int
    issues: tuple[ReviewIssue, ...]


class ReviewLoadError(ValueError):
    """Raised when a review JSONL file has an invalid record."""


def _load_error(path: Path, line_number: int, message: str) -> ReviewLoadError:
    return ReviewLoadError(f"{path}:{line_number}: {message}")


def _require_non_empty_string(
    raw: Mapping[str, Any],
    field_name: str,
    path: Path,
    line_number: int,
) -> str:
    value = raw.get(field_name)

    if not isinstance(value, str) or not value.strip():
        raise _load_error(
            path,
            line_number,
            f"{field_name} must be a non-empty string",
        )

    return value


def _parse_scores(
    value: Any,
    path: Path,
    line_number: int,
) -> dict[str, int]:
    if not isinstance(value, dict):
        raise _load_error(
            path,
            line_number,
            "scores must be an object",
        )

    missing_dimensions = sorted(set(SCORE_DIMENSIONS) - set(value))
    unexpected_dimensions = sorted(set(value) - set(SCORE_DIMENSIONS))

    if missing_dimensions:
        raise _load_error(
            path,
            line_number,
            f"scores is missing dimensions: {missing_dimensions}",
        )

    if unexpected_dimensions:
        raise _load_error(
            path,
            line_number,
            f"scores has unexpected dimensions: {unexpected_dimensions}",
        )

    scores: dict[str, int] = {}

    for dimension in SCORE_DIMENSIONS:
        score = value[dimension]

        if isinstance(score, bool) or not isinstance(score, int):
            raise _load_error(
                path,
                line_number,
                f"{dimension} score must be an integer",
            )

        if score < 0 or score > 2:
            raise _load_error(
                path,
                line_number,
                f"{dimension} score must be between 0 and 2",
            )

        scores[dimension] = score

    return scores


def _parse_review_record(
    raw: Any,
    path: Path,
    line_number: int,
) -> ReviewRecord:
    if not isinstance(raw, dict):
        raise _load_error(
            path,
            line_number,
            "review record must be an object",
        )

    group_id = _require_non_empty_string(
        raw,
        "group_id",
        path,
        line_number,
    )
    reviewer = _require_non_empty_string(
        raw,
        "reviewer",
        path,
        line_number,
    )
    review_notes = _require_non_empty_string(
        raw,
        "review_notes",
        path,
        line_number,
    )

    scores = _parse_scores(raw.get("scores"), path, line_number)

    total_score = raw.get("total_score")
    if isinstance(total_score, bool) or not isinstance(total_score, int):
        raise _load_error(
            path,
            line_number,
            "total_score must be an integer",
        )

    critical_zero = raw.get("critical_zero")
    if not isinstance(critical_zero, bool):
        raise _load_error(
            path,
            line_number,
            "critical_zero must be a boolean",
        )

    decision = raw.get("decision")
    if decision not in DECISIONS:
        raise _load_error(
            path,
            line_number,
            f"decision must be one of {sorted(DECISIONS)}",
        )

    return ReviewRecord(
        group_id=group_id,
        reviewer=reviewer,
        scores=scores,
        total_score=total_score,
        critical_zero=critical_zero,
        decision=decision,
        review_notes=review_notes,
    )


def load_reviews(path: str | Path) -> list[ReviewRecord]:
    """Load and structurally validate one review JSONL file."""
    review_path = Path(path)
    reviews: list[ReviewRecord] = []

    with review_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise _load_error(
                    review_path,
                    line_number,
                    f"invalid JSON: {error.msg}",
                ) from error

            reviews.append(
                _parse_review_record(
                    raw,
                    review_path,
                    line_number,
                )
            )

    return reviews


def expected_decision(total_score: int, critical_zero: bool) -> str:
    """Calculate the required decision from the scoring policy."""
    if critical_zero:
        return "reject"

    if total_score >= 10:
        return "pass"

    if total_score >= 8:
        return "review"

    return "reject"


def validate_reviews(
    candidates: Iterable[BoundaryRecord],
    reviews: Iterable[ReviewRecord],
) -> ReviewReport:
    """Validate review calculations and candidate coverage."""
    candidate_list = list(candidates)
    review_list = list(reviews)
    issues: list[ReviewIssue] = []

    candidate_ids = {record.group_id for record in candidate_list}
    review_id_counts = Counter(review.group_id for review in review_list)
    review_ids = set(review_id_counts)

    duplicate_review_ids = tuple(
        sorted(group_id for group_id, count in review_id_counts.items() if count > 1)
    )

    if duplicate_review_ids:
        issues.append(
            ReviewIssue(
                severity="error",
                code="duplicate_review",
                message="one or more groups have multiple review records",
                group_ids=duplicate_review_ids,
            )
        )

    missing_review_ids = tuple(sorted(candidate_ids - review_ids))
    if missing_review_ids:
        issues.append(
            ReviewIssue(
                severity="error",
                code="missing_review",
                message="candidate groups are missing review records",
                group_ids=missing_review_ids,
            )
        )

    unexpected_review_ids = tuple(sorted(review_ids - candidate_ids))
    if unexpected_review_ids:
        issues.append(
            ReviewIssue(
                severity="error",
                code="unexpected_review",
                message="review records refer to unknown candidate groups",
                group_ids=unexpected_review_ids,
            )
        )

    checked_group_ids: set[str] = set()

    for review in review_list:
        if review.group_id in checked_group_ids:
            continue

        checked_group_ids.add(review.group_id)

        calculated_total = sum(review.scores.values())
        calculated_critical_zero = any(
            review.scores[dimension] == 0 for dimension in CRITICAL_DIMENSIONS
        )
        calculated_decision = expected_decision(
            calculated_total,
            calculated_critical_zero,
        )

        if review.total_score != calculated_total:
            issues.append(
                ReviewIssue(
                    severity="error",
                    code="total_score_mismatch",
                    message=(
                        f"recorded total is {review.total_score}, "
                        f"but calculated total is {calculated_total}"
                    ),
                    group_ids=(review.group_id,),
                )
            )

        if review.critical_zero != calculated_critical_zero:
            issues.append(
                ReviewIssue(
                    severity="error",
                    code="critical_zero_mismatch",
                    message=(
                        f"recorded critical_zero is {review.critical_zero}, "
                        "but calculated value is "
                        f"{calculated_critical_zero}"
                    ),
                    group_ids=(review.group_id,),
                )
            )

        if review.decision != calculated_decision:
            issues.append(
                ReviewIssue(
                    severity="error",
                    code="decision_mismatch",
                    message=(
                        f"recorded decision is {review.decision!r}, "
                        f"but calculated decision is "
                        f"{calculated_decision!r}"
                    ),
                    group_ids=(review.group_id,),
                )
            )

    error_count = sum(issue.severity == "error" for issue in issues)
    warning_count = sum(issue.severity == "warning" for issue in issues)

    status = "fail" if error_count else "pass"

    return ReviewReport(
        status=status,
        candidate_count=len(candidate_list),
        review_count=len(review_list),
        error_count=error_count,
        warning_count=warning_count,
        issues=tuple(issues),
    )


def main() -> None:
    """Validate one candidate dataset and its human reviews."""
    parser = argparse.ArgumentParser(
        description="Validate human review records for a candidate dataset."
    )
    parser.add_argument(
        "candidate_path",
        type=Path,
        help="Path to the candidate JSONL dataset.",
    )
    parser.add_argument(
        "review_path",
        type=Path,
        help="Path to the review JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path used to save the validation report.",
    )
    args = parser.parse_args()

    candidates = load_jsonl(args.candidate_path)
    reviews = load_reviews(args.review_path)
    report = validate_reviews(candidates, reviews)

    report_json = json.dumps(
        asdict(report),
        ensure_ascii=False,
        indent=2,
    )
    print(report_json)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
