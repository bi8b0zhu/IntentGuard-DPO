import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from data.loader import load_jsonl
from data.manifest import calculate_sha256


@dataclass(frozen=True)
class VerificationIssue:
    """One mismatch found while verifying a dataset manifest."""

    code: str
    subject: str
    message: str


@dataclass(frozen=True)
class VerificationReport:
    """Summary of one manifest verification operation."""

    status: str
    manifest_path: str
    checked_file_count: int
    issues: tuple[VerificationIssue, ...]


class ManifestVerificationError(ValueError):
    """Raised when a manifest cannot be parsed or verified."""


def load_manifest(path: Path) -> dict[str, Any]:
    """Load a manifest JSON object."""
    if not path.is_file():
        raise ManifestVerificationError(
            f"manifest does not exist: {path}"
        )

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ManifestVerificationError(
            f"manifest is not valid JSON: {path}"
        ) from error

    if not isinstance(raw, dict):
        raise ManifestVerificationError(
            "manifest root must be a JSON object"
        )

    required_fields = {
        "manifest_schema_version",
        "dataset_name",
        "dataset_version",
        "dataset",
        "candidate_source",
        "review_source",
        "group_count",
        "prompt_count",
        "category_counts",
        "group_ids",
    }
    missing_fields = sorted(required_fields - raw.keys())

    if missing_fields:
        raise ManifestVerificationError(
            f"manifest is missing required fields: {missing_fields}"
        )

    if raw["manifest_schema_version"] != 1:
        raise ManifestVerificationError(
            "unsupported manifest_schema_version: "
            f"{raw['manifest_schema_version']}"
        )

    return raw


def resolve_stored_path(
    stored_path: str,
    root_path: Path,
) -> Path:
    """Resolve an absolute or project-relative path from a manifest."""
    path = Path(stored_path)

    if path.is_absolute():
        return path

    return root_path / path


def verify_file_fingerprint(
    subject: str,
    expected: dict[str, Any],
    root_path: Path,
) -> tuple[Path, list[VerificationIssue]]:
    """Compare one current file with its stored fingerprint."""
    issues: list[VerificationIssue] = []

    for field in ("path", "sha256", "size_bytes"):
        if field not in expected:
            raise ManifestVerificationError(
                f"{subject} fingerprint is missing field: {field}"
            )

    current_path = resolve_stored_path(
        str(expected["path"]),
        root_path,
    )

    if not current_path.is_file():
        issues.append(
            VerificationIssue(
                code="missing_file",
                subject=subject,
                message=f"file does not exist: {current_path}",
            )
        )
        return current_path, issues

    current_size = current_path.stat().st_size
    expected_size = int(expected["size_bytes"])

    if current_size != expected_size:
        issues.append(
            VerificationIssue(
                code="size_mismatch",
                subject=subject,
                message=(
                    f"expected {expected_size} bytes, "
                    f"found {current_size} bytes"
                ),
            )
        )

    current_hash = calculate_sha256(current_path)
    expected_hash = str(expected["sha256"])

    if current_hash != expected_hash:
        issues.append(
            VerificationIssue(
                code="sha256_mismatch",
                subject=subject,
                message=(
                    f"expected {expected_hash}, "
                    f"found {current_hash}"
                ),
            )
        )

    return current_path, issues


def verify_dataset_summary(
    dataset_path: Path,
    manifest: dict[str, Any],
) -> list[VerificationIssue]:
    """Compare the current dataset summary with stored values."""
    issues: list[VerificationIssue] = []

    if not dataset_path.is_file():
        return issues

    try:
        records = load_jsonl(dataset_path)
    except Exception as error:
        issues.append(
            VerificationIssue(
                code="dataset_load_error",
                subject="dataset",
                message=f"dataset could not be loaded: {error}",
            )
        )
        return issues

    current_group_ids = [
        record.group_id for record in records
    ]
    current_group_count = len(records)
    current_prompt_count = sum(
        len(record.prompts) for record in records
    )
    current_category_counts = dict(
        sorted(
            Counter(
                record.category for record in records
            ).items()
        )
    )

    expected_values = {
        "group_count": manifest["group_count"],
        "prompt_count": manifest["prompt_count"],
        "category_counts": manifest["category_counts"],
        "group_ids": manifest["group_ids"],
    }
    current_values = {
        "group_count": current_group_count,
        "prompt_count": current_prompt_count,
        "category_counts": current_category_counts,
        "group_ids": current_group_ids,
    }

    for field, expected_value in expected_values.items():
        current_value = current_values[field]

        if current_value != expected_value:
            issues.append(
                VerificationIssue(
                    code=f"{field}_mismatch",
                    subject="dataset",
                    message=(
                        f"expected {expected_value!r}, "
                        f"found {current_value!r}"
                    ),
                )
            )

    return issues


def verify_manifest(
    manifest_path: Path,
    *,
    root_path: Path = Path("."),
) -> VerificationReport:
    """Verify files and dataset statistics against a manifest."""
    manifest = load_manifest(manifest_path)
    issues: list[VerificationIssue] = []

    fingerprint_fields = (
        "dataset",
        "candidate_source",
        "review_source",
    )
    resolved_paths: dict[str, Path] = {}

    for subject in fingerprint_fields:
        expected = manifest[subject]

        if not isinstance(expected, dict):
            raise ManifestVerificationError(
                f"{subject} fingerprint must be an object"
            )

        current_path, file_issues = verify_file_fingerprint(
            subject,
            expected,
            root_path,
        )
        resolved_paths[subject] = current_path
        issues.extend(file_issues)

    issues.extend(
        verify_dataset_summary(
            resolved_paths["dataset"],
            manifest,
        )
    )

    return VerificationReport(
        status="pass" if not issues else "fail",
        manifest_path=str(manifest_path),
        checked_file_count=len(fingerprint_fields),
        issues=tuple(issues),
    )


def main() -> None:
    """Verify current files against a stored dataset manifest."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify dataset files and metadata against "
            "an existing manifest."
        )
    )
    parser.add_argument(
        "manifest_path",
        type=Path,
        help="Path to the existing manifest JSON file.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help=(
            "Root directory used to resolve relative paths "
            "stored in the manifest."
        ),
    )
    args = parser.parse_args()

    report = verify_manifest(
        args.manifest_path,
        root_path=args.root,
    )
    print(
        json.dumps(
            asdict(report),
            ensure_ascii=False,
            indent=2,
        )
    )

    if report.status != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()