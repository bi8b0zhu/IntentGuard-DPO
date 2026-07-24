import argparse
import json
from pathlib import Path
from typing import Sequence

from data.dpo_export import (
    DPOExportError,
    prepare_dpo_records,
)
from data.preference_audit import audit_preferences
from data.preference_stats import analyze_preferences
from scripts.audit_preferences import (
    PreferenceAuditFileError,
    load_preference_records,
)
from scripts.export_dpo import (
    DPOExportFileError,
    write_dpo_records,
)


class DPOPipelineOutputError(ValueError):
    """Raised when pipeline output cannot be managed."""


def remove_stale_outputs(
    output_paths: Sequence[Path],
) -> None:
    for output_path in output_paths:
        try:
            output_path.unlink(missing_ok=True)
        except OSError as exc:
            raise DPOPipelineOutputError(
                f"cannot remove stale pipeline output: {output_path}"
            ) from exc


def write_json_report(
    output_path: Path,
    report: dict[str, object],
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    content = (
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")

    try:
        temporary_path.write_text(
            content,
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
    except OSError as exc:
        raise DPOPipelineOutputError(
            f"cannot write pipeline report: {output_path}"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit, analyze, and export resolved preference data for DPO training."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the resolved preference JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for audit, statistics, and DPO outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    audit_output = args.output_dir / "preference_audit_report.json"
    stats_output = args.output_dir / "preference_stats_report.json"
    dpo_output = args.output_dir / "dpo_train.jsonl"

    try:
        remove_stale_outputs(
            [
                audit_output,
                stats_output,
                dpo_output,
            ]
        )
    except DPOPipelineOutputError as exc:
        print(f"DPO pipeline output error: {exc}")
        return 2

    try:
        records = load_preference_records(args.input)
    except PreferenceAuditFileError as exc:
        print(f"DPO pipeline input error: {exc}")
        return 2

    audit_report = audit_preferences(records)

    try:
        write_json_report(
            audit_output,
            audit_report.to_dict(),
        )
    except DPOPipelineOutputError as exc:
        print(f"DPO pipeline output error: {exc}")
        return 2

    if not audit_report.passed:
        print(
            "DPO pipeline blocked: "
            f"audit_errors={audit_report.error_count}, "
            f"audit_report={audit_output}"
        )
        return 1

    try:
        dpo_records = prepare_dpo_records(records)
    except DPOExportError as exc:
        print(f"DPO pipeline blocked: {exc}")
        return 1

    stats_report = analyze_preferences(records)

    try:
        write_json_report(
            stats_output,
            stats_report.to_dict(),
        )
        write_dpo_records(
            dpo_output,
            dpo_records,
        )
    except (
        DPOPipelineOutputError,
        DPOExportFileError,
    ) as exc:
        print(f"DPO pipeline output error: {exc}")
        return 2

    print(
        "DPO pipeline completed: "
        f"records={len(dpo_records)}, "
        f"audit_errors={audit_report.error_count}, "
        f"warnings={len(stats_report.warnings)}, "
        f"output_dir={args.output_dir}"
    )

    for warning in stats_report.warnings:
        print(f"Warning [{warning.code}]: {warning.message}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
