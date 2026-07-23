import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from data.loader import load_jsonl


@dataclass(frozen=True)
class FileFingerprint:
    """Identity information for one dataset-related file."""

    path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class DatasetManifest:
    """Version and provenance information for one approved dataset."""

    manifest_schema_version: int
    dataset_name: str
    dataset_version: str
    created_at_utc: str
    dataset: FileFingerprint
    candidate_source: FileFingerprint
    review_source: FileFingerprint
    group_count: int
    prompt_count: int
    category_counts: dict[str, int]
    group_ids: tuple[str, ...]


class ManifestError(ValueError):
    """Raised when a dataset manifest cannot be safely created."""


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 hash of a file without loading it all at once."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def fingerprint_file(path: Path) -> FileFingerprint:
    """Create a fingerprint for one existing file."""
    if not path.is_file():
        raise ManifestError(f"file does not exist: {path}")

    return FileFingerprint(
        path=str(path),
        sha256=calculate_sha256(path),
        size_bytes=path.stat().st_size,
    )


def build_manifest(
    dataset_path: Path,
    candidate_path: Path,
    review_path: Path,
    *,
    dataset_name: str,
    dataset_version: str,
) -> DatasetManifest:
    """Inspect an approved dataset and build its manifest."""
    if not dataset_name.strip():
        raise ManifestError("dataset_name must not be empty")

    if not dataset_version.strip():
        raise ManifestError("dataset_version must not be empty")

    records = load_jsonl(dataset_path)

    if not records:
        raise ManifestError("approved dataset must not be empty")

    group_ids = tuple(record.group_id for record in records)

    if len(group_ids) != len(set(group_ids)):
        duplicate_ids = sorted(
            group_id for group_id, count in Counter(group_ids).items() if count > 1
        )
        raise ManifestError(
            f"approved dataset contains duplicate group IDs: {duplicate_ids}"
        )

    category_counts = dict(
        sorted(Counter(record.category for record in records).items())
    )
    prompt_count = sum(len(record.prompts) for record in records)

    return DatasetManifest(
        manifest_schema_version=1,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset=fingerprint_file(dataset_path),
        candidate_source=fingerprint_file(candidate_path),
        review_source=fingerprint_file(review_path),
        group_count=len(records),
        prompt_count=prompt_count,
        category_counts=category_counts,
        group_ids=group_ids,
    )


def write_manifest(
    manifest: DatasetManifest,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write a manifest atomically without silently replacing a file."""
    if output_path.exists() and not overwrite:
        raise ManifestError(
            f"output already exists: {output_path}. "
            "Use --overwrite only after checking the existing manifest."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_json = json.dumps(
        asdict(manifest),
        ensure_ascii=False,
        indent=2,
    )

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
        temporary_file.write(manifest_json + "\n")

    try:
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def main() -> None:
    """Create a version manifest for an approved dataset."""
    parser = argparse.ArgumentParser(
        description="Create a manifest for an approved dataset."
    )
    parser.add_argument(
        "dataset_path",
        type=Path,
        help="Path to the approved JSONL dataset.",
    )
    parser.add_argument(
        "--candidate-source",
        required=True,
        type=Path,
        help="Candidate JSONL file from which the dataset was promoted.",
    )
    parser.add_argument(
        "--review-source",
        required=True,
        type=Path,
        help="Human-review JSONL file used during promotion.",
    )
    parser.add_argument(
        "--name",
        required=True,
        dest="dataset_name",
        help="Stable dataset name.",
    )
    parser.add_argument(
        "--version",
        required=True,
        dest="dataset_version",
        help="Dataset version such as 1.0.0.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination of the manifest JSON file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of an existing manifest.",
    )
    args = parser.parse_args()

    manifest = build_manifest(
        args.dataset_path,
        args.candidate_source,
        args.review_source,
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
    )

    write_manifest(
        manifest,
        args.output,
        overwrite=args.overwrite,
    )

    print(
        json.dumps(
            asdict(manifest),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
