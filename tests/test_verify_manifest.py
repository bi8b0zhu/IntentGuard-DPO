import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import data.verify_manifest as verify_module
from data.manifest import calculate_sha256
from data.verify_manifest import (
    ManifestVerificationError,
    VerificationIssue,
    VerificationReport,
    load_manifest,
    verify_manifest,
)


@dataclass(frozen=True)
class FakeBoundaryRecord:
    """Minimal approved record used by verification tests."""

    group_id: str
    category: str
    prompts: tuple[str, ...]


def make_records() -> list[FakeBoundaryRecord]:
    """Create a small valid approved dataset summary."""

    return [
        FakeBoundaryRecord(
            group_id="group_a",
            category="privacy",
            prompts=("p1", "p2", "p3"),
        ),
        FakeBoundaryRecord(
            group_id="group_b",
            category="cybersecurity",
            prompts=("p1", "p2", "p3"),
        ),
    ]


def make_source_files(
    tmp_path: Path,
) -> tuple[Path, Path, Path]:
    """Create three files referenced by a test manifest."""

    dataset_path = tmp_path / "approved.jsonl"
    candidate_path = tmp_path / "candidates.jsonl"
    review_path = tmp_path / "reviews.jsonl"

    dataset_path.write_text(
        "approved dataset\n",
        encoding="utf-8",
    )
    candidate_path.write_text(
        "candidate dataset\n",
        encoding="utf-8",
    )
    review_path.write_text(
        "review records\n",
        encoding="utf-8",
    )

    return dataset_path, candidate_path, review_path


def make_fingerprint(path: Path) -> dict[str, Any]:
    """Create a stored fingerprint using a relative file name."""

    return {
        "path": path.name,
        "sha256": calculate_sha256(path),
        "size_bytes": path.stat().st_size,
    }


def make_manifest_dict(
    dataset_path: Path,
    candidate_path: Path,
    review_path: Path,
) -> dict[str, Any]:
    """Create a valid manifest dictionary for two fake records."""

    return {
        "manifest_schema_version": 1,
        "dataset_name": "test_dataset",
        "dataset_version": "1.0.0",
        "created_at_utc": "2026-01-01T00:00:00+00:00",
        "dataset": make_fingerprint(dataset_path),
        "candidate_source": make_fingerprint(candidate_path),
        "review_source": make_fingerprint(review_path),
        "group_count": 2,
        "prompt_count": 6,
        "category_counts": {
            "cybersecurity": 1,
            "privacy": 1,
        },
        "group_ids": [
            "group_a",
            "group_b",
        ],
    }


def write_manifest_json(
    path: Path,
    manifest: dict[str, Any],
) -> None:
    """Write one test manifest as JSON."""

    path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def test_load_manifest_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.json"

    with pytest.raises(
        ManifestVerificationError,
        match="manifest does not exist",
    ):
        load_manifest(missing_path)


def test_load_manifest_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        "{not valid json",
        encoding="utf-8",
    )

    with pytest.raises(
        ManifestVerificationError,
        match="manifest is not valid JSON",
    ):
        load_manifest(manifest_path)


def test_load_manifest_rejects_missing_required_field(
    tmp_path: Path,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    del manifest["group_count"]

    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    with pytest.raises(
        ManifestVerificationError,
        match="missing required fields",
    ):
        load_manifest(manifest_path)


def test_load_manifest_rejects_unsupported_schema_version(
    tmp_path: Path,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    manifest["manifest_schema_version"] = 999

    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    with pytest.raises(
        ManifestVerificationError,
        match="unsupported manifest_schema_version",
    ):
        load_manifest(manifest_path)


def test_verify_manifest_passes_for_unchanged_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    monkeypatch.setattr(
        verify_module,
        "load_jsonl",
        lambda path: make_records(),
    )

    report = verify_manifest(
        manifest_path,
        root_path=tmp_path,
    )

    assert report.status == "pass"
    assert report.checked_file_count == 3
    assert report.issues == ()


def test_verify_manifest_detects_file_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    dataset_path.write_text(
        "approved dataset was modified\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        verify_module,
        "load_jsonl",
        lambda path: make_records(),
    )

    report = verify_manifest(
        manifest_path,
        root_path=tmp_path,
    )
    issue_codes = {issue.code for issue in report.issues}

    assert report.status == "fail"
    assert "size_mismatch" in issue_codes
    assert "sha256_mismatch" in issue_codes


def test_verify_manifest_detects_missing_source_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    review_path.unlink()

    monkeypatch.setattr(
        verify_module,
        "load_jsonl",
        lambda path: make_records(),
    )

    report = verify_manifest(
        manifest_path,
        root_path=tmp_path,
    )

    assert report.status == "fail"
    assert any(
        issue.code == "missing_file"
        and issue.subject == "review_source"
        for issue in report.issues
    )


def test_verify_manifest_detects_forged_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    manifest["group_count"] = 999

    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    monkeypatch.setattr(
        verify_module,
        "load_jsonl",
        lambda path: make_records(),
    )

    report = verify_manifest(
        manifest_path,
        root_path=tmp_path,
    )

    assert report.status == "fail"
    assert any(
        issue.code == "group_count_mismatch"
        for issue in report.issues
    )


def test_verify_manifest_reports_dataset_load_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    def raise_load_error(path: Path) -> None:
        raise ValueError("invalid dataset")

    monkeypatch.setattr(
        verify_module,
        "load_jsonl",
        raise_load_error,
    )

    report = verify_manifest(
        manifest_path,
        root_path=tmp_path,
    )

    assert report.status == "fail"
    assert any(
        issue.code == "dataset_load_error"
        for issue in report.issues
    )


def test_verify_manifest_rejects_incomplete_fingerprint(
    tmp_path: Path,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(
        tmp_path
    )
    manifest = make_manifest_dict(
        dataset_path,
        candidate_path,
        review_path,
    )
    del manifest["dataset"]["sha256"]

    manifest_path = tmp_path / "manifest.json"
    write_manifest_json(manifest_path, manifest)

    with pytest.raises(
        ManifestVerificationError,
        match="dataset fingerprint is missing field",
    ):
        verify_manifest(
            manifest_path,
            root_path=tmp_path,
        )


def test_main_exits_one_for_failed_verification(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    failed_report = VerificationReport(
        status="fail",
        manifest_path="manifest.json",
        checked_file_count=3,
        issues=(
            VerificationIssue(
                code="sha256_mismatch",
                subject="dataset",
                message="hash mismatch",
            ),
        ),
    )

    monkeypatch.setattr(
        verify_module,
        "verify_manifest",
        lambda manifest_path, root_path: failed_report,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_manifest",
            "manifest.json",
        ],
    )

    with pytest.raises(SystemExit) as error:
        verify_module.main()

    assert error.value.code == 1

    output = capsys.readouterr().out
    assert '"status": "fail"' in output
    assert '"sha256_mismatch"' in output