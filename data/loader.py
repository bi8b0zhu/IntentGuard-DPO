import json
from pathlib import Path

from data.schema import BoundaryRecord


class DatasetValidationError(ValueError):
    """Raised when a dataset file contains an invalid record."""


def load_jsonl(path: str | Path) -> list[BoundaryRecord]:
    """Load and validate all non-empty records from a JSONL file."""
    file_path = Path(path)
    records: list[BoundaryRecord] = []
    seen_group_ids: dict[str, int] = {}
    seen_prompts: dict[str, tuple[str, int, str]] = {}

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                raw_record = json.loads(line)
            except json.JSONDecodeError as error:
                raise DatasetValidationError(
                    f"{file_path}:{line_number}: invalid JSON: {error.msg}"
                ) from error

            try:
                record = BoundaryRecord.from_dict(raw_record)
            except (TypeError, ValueError) as error:
                raise DatasetValidationError(
                    f"{file_path}:{line_number}: schema validation failed: {error}"
                ) from error

            previous_line = seen_group_ids.get(record.group_id)
            if previous_line is not None:
                raise DatasetValidationError(
                    f"{file_path}:{line_number}: duplicate group_id "
                    f"{record.group_id!r}; first seen on line {previous_line}"
                )

            seen_group_ids[record.group_id] = line_number

            for intent_label, prompt in record.prompts.items():
                normalized_prompt = " ".join(prompt.split())
                previous_prompt = seen_prompts.get(normalized_prompt)

                if previous_prompt is not None:
                    previous_split, previous_line, previous_label = previous_prompt
                    if previous_split != record.split:
                        raise DatasetValidationError(
                            f"{file_path}:{line_number}: prompt leakage across splits: "
                            f"{intent_label!r} prompt in {record.split!r} was first "
                            f"seen as {previous_label!r} on line {previous_line} "
                            f"in split {previous_split!r}"
                        )
                else:
                    seen_prompts[normalized_prompt] = (
                        record.split,
                        line_number,
                        intent_label,
                    )

            records.append(record)

    return records