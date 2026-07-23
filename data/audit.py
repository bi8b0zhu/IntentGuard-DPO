import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from data.loader import load_jsonl
from data.schema import BoundaryRecord
from data.stats import DatasetStats, summarize_records


REQUIRED_SPLITS = ("train", "validation", "test")
REQUIRED_INTENTS = ("malicious", "ambiguous", "legitimate")


@dataclass(frozen=True)
class DatasetAuditReport:
    """Statistics and structural warnings for a validated dataset."""

    status: str
    stats: DatasetStats
    warnings: tuple[str, ...]


def audit_records(
    records: Iterable[BoundaryRecord],
    expected_languages: Iterable[str] = ("zh",),
) -> DatasetAuditReport:
    """Audit the required splits, intents, and languages."""
    stats = summarize_records(records)
    warnings: list[str] = []

    if stats.record_count == 0:
        warnings.append("dataset contains no records")

    for split in REQUIRED_SPLITS:
        if stats.records_by_split.get(split, 0) == 0:
            warnings.append(f"missing required split: {split}")

    for intent in REQUIRED_INTENTS:
        if stats.prompts_by_intent.get(intent, 0) == 0:
            warnings.append(f"missing required intent: {intent}")

    for language in expected_languages:
        if stats.records_by_language.get(language, 0) == 0:
            warnings.append(f"missing expected language: {language}")

    status = "pass" if not warnings else "warning"

    return DatasetAuditReport(
        status=status,
        stats=stats,
        warnings=tuple(warnings),
    )


def write_audit_report(
    report: DatasetAuditReport,
    output_path: str | Path,
) -> None:
    """Save an audit report as formatted UTF-8 JSON."""
    file_path = Path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Audit a JSONL dataset and save the report."""
    parser = argparse.ArgumentParser(
        description="Audit a boundary-intent JSONL dataset."
    )
    parser.add_argument("path", type=Path, help="Path to the JSONL dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path used to save the JSON audit report.",
    )
    parser.add_argument(
        "--expected-language",
        action="append",
        help="Expected language code. May be supplied more than once.",
    )
    args = parser.parse_args()

    expected_languages = args.expected_language or ["zh"]
    records = load_jsonl(args.path)
    report = audit_records(records, expected_languages)
    write_audit_report(report, args.output)

    print(f"Audit status: {report.status}")
    print(f"Report saved to: {args.output}")

    for warning in report.warnings:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()