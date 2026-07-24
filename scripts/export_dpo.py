import argparse
import json
from pathlib import Path
from typing import Sequence

from data.dpo_export import (
    DPOExportError,
    DPORecord,
    prepare_dpo_records,
)
from scripts.audit_preferences import (
    PreferenceAuditFileError,
    load_preference_records,
)


class DPOExportFileError(ValueError):
    """Raised when the DPO output file cannot be written."""


def write_dpo_records(
    output_path: Path,
    records: Sequence[DPORecord],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    content = "".join(
        json.dumps(
            record.to_dict(),
            ensure_ascii=False,
        )
        + "\n"
        for record in records
    )

    temporary_path = output_path.with_name(f".{output_path.name}.tmp")

    try:
        temporary_path.write_text(
            content,
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
    except OSError as exc:
        raise DPOExportFileError(f"cannot write output file: {output_path}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit resolved preferences and export prompt/chosen/rejected DPO records."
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
        help="Path for the exported DPO JSONL file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        preference_records = load_preference_records(args.input)
    except PreferenceAuditFileError as exc:
        print(f"DPO export input error: {exc}")
        return 2

    try:
        dpo_records = prepare_dpo_records(preference_records)
    except DPOExportError as exc:
        print(f"DPO export blocked: {exc}")
        return 1

    try:
        write_dpo_records(args.output, dpo_records)
    except DPOExportFileError as exc:
        print(f"DPO export output error: {exc}")
        return 2

    print(f"DPO export completed: records={len(dpo_records)}, output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
