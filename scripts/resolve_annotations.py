import argparse
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar

from data.annotation_batch_resolver import (
    AnnotationBatchResolutionError,
    BatchResolution,
    resolve_annotation_batch,
)
from data.annotation_mapping_schema import AnnotationMapping
from data.annotation_resolver import AnnotationResolutionError
from data.annotation_result_schema import AnnotationResult
from data.candidate_schema import CandidateSet


T = TypeVar("T")


class AnnotationFileError(ValueError):
    """Raised when an annotation pipeline file is invalid."""


def load_jsonl(
    path: Path,
    factory: Callable[[Mapping[str, Any]], T],
    record_name: str,
) -> tuple[T, ...]:
    """Load and validate records from one JSONL file."""

    records: list[T] = []

    try:
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    raise AnnotationFileError(
                        f"{path}:{line_number}: blank lines are not allowed"
                    )

                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as error:
                    raise AnnotationFileError(
                        f"{path}:{line_number}: invalid JSON: {error.msg}"
                    ) from error

                if not isinstance(raw, dict):
                    raise AnnotationFileError(
                        f"{path}:{line_number}: {record_name} must be a JSON object"
                    )

                try:
                    record = factory(raw)
                except (KeyError, TypeError, ValueError) as error:
                    raise AnnotationFileError(
                        f"{path}:{line_number}: invalid {record_name}: {error}"
                    ) from error

                records.append(record)
    except FileNotFoundError as error:
        raise AnnotationFileError(f"input file does not exist: {path}") from error

    return tuple(records)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write text so partial output files are not left behind."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_file.write(text)
            temporary_path = Path(temporary_file.name)

        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def validate_file_paths(
    input_paths: Sequence[Path],
    output_paths: Sequence[Path],
) -> None:
    """Prevent outputs from overwriting inputs or each other."""

    resolved_inputs = {path.resolve(strict=False) for path in input_paths}
    resolved_outputs = [path.resolve(strict=False) for path in output_paths]

    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise AnnotationFileError(
            "preference and statistics outputs must use different paths"
        )

    collisions = resolved_inputs.intersection(resolved_outputs)

    if collisions:
        collision = sorted(str(path) for path in collisions)[0]
        raise AnnotationFileError(
            f"output path must not overwrite an input file: {collision}"
        )


def write_preferences(
    path: Path,
    batch: BatchResolution,
) -> None:
    """Write resolved preferences as JSONL."""

    lines = [
        json.dumps(
            preference.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
        )
        for preference in batch.preferences
    ]

    text = "".join(f"{line}\n" for line in lines)
    atomic_write_text(path, text)


def write_stats(
    path: Path,
    batch: BatchResolution,
) -> None:
    """Write batch resolution statistics as JSON."""

    text = json.dumps(
        batch.stats.to_dict(),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    atomic_write_text(path, f"{text}\n")


def run_resolution(
    candidates_path: Path,
    mappings_path: Path,
    results_path: Path,
    preferences_output_path: Path,
    stats_output_path: Path,
) -> BatchResolution:
    """Load, validate, resolve, and save one annotation batch."""

    validate_file_paths(
        [
            candidates_path,
            mappings_path,
            results_path,
        ],
        [
            preferences_output_path,
            stats_output_path,
        ],
    )

    candidate_sets = load_jsonl(
        candidates_path,
        CandidateSet.from_dict,
        "candidate set",
    )
    mappings = load_jsonl(
        mappings_path,
        AnnotationMapping.from_dict,
        "annotation mapping",
    )
    results = load_jsonl(
        results_path,
        AnnotationResult.from_dict,
        "annotation result",
    )

    batch = resolve_annotation_batch(
        candidate_sets,
        mappings,
        results,
    )

    write_preferences(
        preferences_output_path,
        batch,
    )
    write_stats(
        stats_output_path,
        batch,
    )

    return batch


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Resolve anonymous annotation results into trainable preference records."
        )
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="CandidateSet JSONL input path.",
    )
    parser.add_argument(
        "--mappings",
        type=Path,
        required=True,
        help="Private AnnotationMapping JSONL input path.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="AnnotationResult JSONL input path.",
    )
    parser.add_argument(
        "--preferences-output",
        type=Path,
        required=True,
        help="ResolvedPreference JSONL output path.",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        required=True,
        help="Resolution statistics JSON output path.",
    )
    return parser


def main() -> None:
    """Run the annotation resolution command."""

    parser = build_parser()
    arguments = parser.parse_args()

    try:
        batch = run_resolution(
            candidates_path=arguments.candidates,
            mappings_path=arguments.mappings,
            results_path=arguments.results,
            preferences_output_path=(arguments.preferences_output),
            stats_output_path=arguments.stats_output,
        )
    except (
        AnnotationBatchResolutionError,
        AnnotationFileError,
        AnnotationResolutionError,
        OSError,
    ) as error:
        parser.error(str(error))

    print(
        "Resolution completed: "
        f"total={batch.stats.total_results}, "
        f"resolved={batch.stats.resolved}, "
        f"tie={batch.stats.tie}, "
        f"invalid={batch.stats.invalid}"
    )


if __name__ == "__main__":
    main()
