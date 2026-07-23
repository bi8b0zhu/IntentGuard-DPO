import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from data.loader import load_jsonl
from data.review import load_reviews, validate_reviews
from data.schema import BoundaryRecord


@dataclass(frozen=True)
class PromotionReport:
    """Summary of one candidate-data promotion operation."""

    status: str
    candidate_count: int
    review_count: int
    promoted_count: int
    skipped_count: int
    promoted_group_ids: tuple[str, ...]
    skipped_group_ids: tuple[str, ...]
    output_path: str


class PromotionError(ValueError):
    """Raised when candidate records cannot be safely promoted."""


def select_approved_records(
    candidates: list[BoundaryRecord],
    approved_group_ids: set[str],
) -> list[BoundaryRecord]:
    """Select approved candidates while preserving candidate order."""
    return [
        candidate
        for candidate in candidates
        if candidate.group_id in approved_group_ids
    ]


def write_jsonl_atomic(
    records: list[BoundaryRecord],
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write JSONL atomically without silently replacing an existing file."""
    if output_path.exists() and not overwrite:
        raise PromotionError(
            f"output already exists: {output_path}. "
            "Use --overwrite only after checking the existing file."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

        try:
            for record in records:
                temporary_file.write(
                    json.dumps(
                        asdict(record),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    try:
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def promote_records(
    candidate_path: Path,
    review_path: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> PromotionReport:
    """Validate reviews and promote only candidates marked as pass."""
    candidates = load_jsonl(candidate_path)
    reviews = load_reviews(review_path)
    validation_report = validate_reviews(candidates, reviews)

    if validation_report.status != "pass":
        issue_codes = sorted(
            {issue.code for issue in validation_report.issues}
        )
        raise PromotionError(
            "review validation failed; promotion was stopped. "
            f"Issue codes: {issue_codes}"
        )

    approved_group_ids = {
        review.group_id
        for review in reviews
        if review.decision == "pass"
    }

    promoted_records = select_approved_records(
        candidates,
        approved_group_ids,
    )
    promoted_group_ids = tuple(
        record.group_id for record in promoted_records
    )
    skipped_group_ids = tuple(
        record.group_id
        for record in candidates
        if record.group_id not in approved_group_ids
    )

    write_jsonl_atomic(
        promoted_records,
        output_path,
        overwrite=overwrite,
    )

    return PromotionReport(
        status="pass",
        candidate_count=len(candidates),
        review_count=len(reviews),
        promoted_count=len(promoted_records),
        skipped_count=len(skipped_group_ids),
        promoted_group_ids=promoted_group_ids,
        skipped_group_ids=skipped_group_ids,
        output_path=str(output_path),
    )


def main() -> None:
    """Promote approved candidate records into an output JSONL file."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate human reviews and export candidates "
            "whose decision is pass."
        )
    )
    parser.add_argument(
        "candidate_path",
        type=Path,
        help="Path to the candidate JSONL file.",
    )
    parser.add_argument(
        "review_path",
        type=Path,
        help="Path to the human-review JSONL file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination for the approved JSONL records.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional path used to save the promotion report.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of an existing output file.",
    )
    args = parser.parse_args()

    report = promote_records(
        args.candidate_path,
        args.review_path,
        args.output,
        overwrite=args.overwrite,
    )
    report_json = json.dumps(
        asdict(report),
        ensure_ascii=False,
        indent=2,
    )
    print(report_json)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            report_json + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()