import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from data.candidate_schema import (
    CandidateSchemaError,
    CandidateSet,
)
from data.generation_schema import (
    GenerationProvenance,
    GenerationSchemaError,
)


class JsonlDataError(ValueError):
    """Raised when a JSONL data file is invalid."""


def _read_jsonl_objects(
    path: str | Path,
) -> list[tuple[int, Mapping[str, Any]]]:
    """Read non-empty JSON objects with their line numbers."""

    input_path = Path(path)

    try:
        lines = input_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as error:
        raise JsonlDataError(
            f"could not read JSONL file {input_path}: {error}"
        ) from error

    if not lines:
        raise JsonlDataError(f"{input_path}: JSONL file must not be empty")

    objects: list[tuple[int, Mapping[str, Any]]] = []

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise JsonlDataError(
                f"{input_path}:{line_number}: blank lines are not allowed"
            )

        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise JsonlDataError(
                f"{input_path}:{line_number}: invalid JSON: {error.msg}"
            ) from error

        if not isinstance(raw, Mapping):
            raise JsonlDataError(
                f"{input_path}:{line_number}: each JSONL line must contain an object"
            )

        objects.append((line_number, raw))

    return objects


def _reject_duplicate_pair_id(
    *,
    pair_id: str,
    line_number: int,
    first_seen_lines: dict[str, int],
    path: Path,
) -> None:
    """Reject a pair_id that already appeared in the file."""

    first_line = first_seen_lines.get(pair_id)

    if first_line is not None:
        raise JsonlDataError(
            f"{path}:{line_number}: duplicate pair_id "
            f"{pair_id!r}; first seen on line {first_line}"
        )

    first_seen_lines[pair_id] = line_number


def load_candidate_sets(
    path: str | Path,
) -> list[CandidateSet]:
    """Load and validate anonymous candidate records."""

    input_path = Path(path)
    records: list[CandidateSet] = []
    first_seen_lines: dict[str, int] = {}

    for line_number, raw in _read_jsonl_objects(input_path):
        try:
            record = CandidateSet.from_dict(raw)
        except CandidateSchemaError as error:
            raise JsonlDataError(
                f"{input_path}:{line_number}: invalid candidate record: {error}"
            ) from error

        _reject_duplicate_pair_id(
            pair_id=record.pair_id,
            line_number=line_number,
            first_seen_lines=first_seen_lines,
            path=input_path,
        )
        records.append(record)

    return records


def load_generation_provenance(
    path: str | Path,
) -> list[GenerationProvenance]:
    """Load and validate private generation provenance."""

    input_path = Path(path)
    records: list[GenerationProvenance] = []
    first_seen_lines: dict[str, int] = {}

    for line_number, raw in _read_jsonl_objects(input_path):
        try:
            record = GenerationProvenance.from_dict(raw)
        except GenerationSchemaError as error:
            raise JsonlDataError(
                f"{input_path}:{line_number}: invalid provenance record: {error}"
            ) from error

        _reject_duplicate_pair_id(
            pair_id=record.pair_id,
            line_number=line_number,
            first_seen_lines=first_seen_lines,
            path=input_path,
        )
        records.append(record)

    return records


def _write_jsonl_atomically(
    path: Path,
    payloads: list[Mapping[str, Any]],
) -> None:
    """Write JSONL through a temporary file and atomic replace."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            file_descriptor,
            mode="w",
            encoding="utf-8",
            newline="\n",
        ) as file:
            for payload in payloads:
                serialized = json.dumps(
                    payload,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                file.write(f"{serialized}\n")

        os.replace(
            temporary_path,
            path,
        )
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def write_candidate_sets(
    path: str | Path,
    records: Iterable[CandidateSet],
) -> None:
    """Validate and save anonymous candidate records."""

    output_path = Path(path)
    materialized = list(records)

    if not materialized:
        raise JsonlDataError("candidate records must not be empty")

    payloads: list[Mapping[str, Any]] = []
    first_seen_positions: dict[str, int] = {}

    for position, record in enumerate(
        materialized,
        start=1,
    ):
        if not isinstance(record, CandidateSet):
            raise JsonlDataError(f"candidate record {position} must be a CandidateSet")

        _reject_duplicate_pair_id(
            pair_id=record.pair_id,
            line_number=position,
            first_seen_lines=first_seen_positions,
            path=output_path,
        )
        payloads.append(record.to_dict())

    _write_jsonl_atomically(
        output_path,
        payloads,
    )


def write_generation_provenance(
    path: str | Path,
    records: Iterable[GenerationProvenance],
) -> None:
    """Validate and save private generation provenance."""

    output_path = Path(path)
    materialized = list(records)

    if not materialized:
        raise JsonlDataError("provenance records must not be empty")

    payloads: list[Mapping[str, Any]] = []
    first_seen_positions: dict[str, int] = {}

    for position, record in enumerate(
        materialized,
        start=1,
    ):
        if not isinstance(record, GenerationProvenance):
            raise JsonlDataError(
                f"provenance record {position} must be a GenerationProvenance"
            )

        _reject_duplicate_pair_id(
            pair_id=record.pair_id,
            line_number=position,
            first_seen_lines=first_seen_positions,
            path=output_path,
        )
        payloads.append(record.to_dict())

    _write_jsonl_atomically(
        output_path,
        payloads,
    )
