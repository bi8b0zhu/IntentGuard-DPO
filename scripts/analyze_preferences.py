import argparse
import json
from pathlib import Path
from typing import Sequence

from data.preference_stats import analyze_preferences
from scripts.audit_preferences import (
    PreferenceAuditFileError,
    load_preference_records,
)


class PreferenceStatsFileError(ValueError):
    """Raised when the statistics report cannot be written."""


def write_stats_report(
    output_path: Path,
    report: dict[str, object],
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    content = (
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    try:
        temporary_path.write_text(
            content,
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
    except OSError as exc:
        raise PreferenceStatsFileError(
            f"cannot write statistics report: {output_path}"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze category balance, duplicates, lengths, "
            "and refusal concentration in preference data."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the resolved preference JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path for the preference statistics JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        records = load_preference_records(args.input)
    except PreferenceAuditFileError as exc:
        print(f"Preference statistics input error: {exc}")
        return 2

    report = analyze_preferences(records)

    try:
        write_stats_report(
            args.output,
            report.to_dict(),
        )
    except PreferenceStatsFileError as exc:
        print(f"Preference statistics output error: {exc}")
        return 2

    print(
        "Preference statistics completed: "
        f"total={report.total_records}, "
        f"duplicates={report.duplicate_record_count}, "
        f"warnings={len(report.warnings)}, "
        f"output={args.output}"
    )

    for warning in report.warnings:
        print(f"Warning [{warning.code}]: {warning.message}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
