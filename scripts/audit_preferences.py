import argparse
import json
from pathlib import Path
from typing import Sequence

from data.preference_audit import (
    PreferenceAuditInputError,
    PreferenceAuditRecord,
    audit_preferences,
)


class PreferenceAuditFileError(ValueError):
    """Raised when a preference JSONL file cannot be loaded."""


def load_preference_records(
    input_path: Path,
) -> list[PreferenceAuditRecord]:
    records: list[PreferenceAuditRecord] = []

    try:
        lines = input_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise PreferenceAuditFileError(f"cannot read input file: {input_path}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise PreferenceAuditFileError(
                f"line {line_number}: blank lines are not allowed"
            )

        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PreferenceAuditFileError(
                f"line {line_number}: invalid JSON: {exc.msg}"
            ) from exc

        if not isinstance(raw, dict):
            raise PreferenceAuditFileError(
                f"line {line_number}: record must be a JSON object"
            )

        try:
            record = PreferenceAuditRecord.from_dict(raw)
        except PreferenceAuditInputError as exc:
            raise PreferenceAuditFileError(f"line {line_number}: {exc}") from exc

        records.append(record)

    return records


def write_report(
    output_path: Path,
    report: dict[str, object],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Audit resolved preference records before DPO export.")
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the resolved preference JSONL file.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        required=True,
        help="Path for the JSON audit report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        records = load_preference_records(args.input)
    except PreferenceAuditFileError as exc:
        print(f"Audit input error: {exc}")
        return 2

    report = audit_preferences(records)
    write_report(args.report_output, report.to_dict())

    print(
        "Preference audit completed: "
        f"total={report.total_records}, "
        f"errors={report.error_count}, "
        f"warnings={report.warning_count}, "
        f"passed={str(report.passed).lower()}"
    )

    if not report.passed:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
