import json
from dataclasses import dataclass
from pathlib import Path

import pytest

import data.manifest as manifest_module
from data.manifest import (
    DatasetManifest,
    FileFingerprint,
    ManifestError,
    build_manifest,
    calculate_sha256,
    fingerprint_file,
    write_manifest,
)


@dataclass(frozen=True)
class FakeBoundaryRecord:
    """Minimal dataset record used by manifest tests."""

    group_id: str
    category: str
    prompts: tuple[str, ...]


def make_source_files(
    tmp_path: Path,
) -> tuple[Path, Path, Path]:
    """Create the three files fingerprinted by a manifest."""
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


def make_manifest() -> DatasetManifest:
    """Create a small manifest for write tests."""
    fingerprint = FileFingerprint(
        path="data/approved/test.jsonl",
        sha256="a" * 64,
        size_bytes=100,
    )

    return DatasetManifest(
        manifest_schema_version=1,
        dataset_name="test_dataset",
        dataset_version="1.0.0",
        created_at_utc="2026-01-01T00:00:00+00:00",
        dataset=fingerprint,
        candidate_source=fingerprint,
        review_source=fingerprint,
        group_count=1,
        prompt_count=3,
        category_counts={"privacy": 1},
        group_ids=("group_a",),
    )


def test_calculate_sha256_returns_expected_hash(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "sample.txt"
    file_path.write_bytes(b"abc")

    digest = calculate_sha256(file_path)

    assert digest == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert len(digest) == 64


def test_hash_changes_after_file_tampering(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "dataset.jsonl"
    file_path.write_text(
        "original content\n",
        encoding="utf-8",
    )
    original_hash = calculate_sha256(file_path)

    file_path.write_text(
        "modified content\n",
        encoding="utf-8",
    )
    modified_hash = calculate_sha256(file_path)

    assert modified_hash != original_hash


def test_fingerprint_file_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.jsonl"

    with pytest.raises(
        ManifestError,
        match="file does not exist",
    ):
        fingerprint_file(missing_path)


def test_build_manifest_calculates_dataset_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(tmp_path)
    records = [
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
        FakeBoundaryRecord(
            group_id="group_c",
            category="privacy",
            prompts=("p1", "p2", "p3"),
        ),
    ]

    monkeypatch.setattr(
        manifest_module,
        "load_jsonl",
        lambda path: records,
    )

    manifest = build_manifest(
        dataset_path,
        candidate_path,
        review_path,
        dataset_name="test_dataset",
        dataset_version="1.0.0",
    )

    assert manifest.group_count == 3
    assert manifest.prompt_count == 9
    assert manifest.category_counts == {
        "cybersecurity": 1,
        "privacy": 2,
    }
    assert manifest.group_ids == (
        "group_a",
        "group_b",
        "group_c",
    )
    assert len(manifest.dataset.sha256) == 64


def test_build_manifest_rejects_duplicate_group_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(tmp_path)
    records = [
        FakeBoundaryRecord(
            group_id="group_a",
            category="privacy",
            prompts=("p1",),
        ),
        FakeBoundaryRecord(
            group_id="group_a",
            category="cybersecurity",
            prompts=("p2",),
        ),
    ]

    monkeypatch.setattr(
        manifest_module,
        "load_jsonl",
        lambda path: records,
    )

    with pytest.raises(
        ManifestError,
        match="duplicate group IDs",
    ):
        build_manifest(
            dataset_path,
            candidate_path,
            review_path,
            dataset_name="test_dataset",
            dataset_version="1.0.0",
        )


def test_build_manifest_rejects_empty_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(tmp_path)

    monkeypatch.setattr(
        manifest_module,
        "load_jsonl",
        lambda path: [],
    )

    with pytest.raises(
        ManifestError,
        match="approved dataset must not be empty",
    ):
        build_manifest(
            dataset_path,
            candidate_path,
            review_path,
            dataset_name="test_dataset",
            dataset_version="1.0.0",
        )


@pytest.mark.parametrize(
    ("dataset_name", "dataset_version", "message"),
    [
        ("   ", "1.0.0", "dataset_name must not be empty"),
        ("test_dataset", "   ", "dataset_version must not be empty"),
    ],
)
def test_build_manifest_rejects_blank_metadata(
    tmp_path: Path,
    dataset_name: str,
    dataset_version: str,
    message: str,
) -> None:
    dataset_path, candidate_path, review_path = make_source_files(tmp_path)

    with pytest.raises(
        ManifestError,
        match=message,
    ):
        build_manifest(
            dataset_path,
            candidate_path,
            review_path,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
        )


def test_write_manifest_creates_valid_json(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "manifest.json"

    write_manifest(
        make_manifest(),
        output_path,
    )

    raw = json.loads(output_path.read_text(encoding="utf-8"))

    assert raw["dataset_name"] == "test_dataset"
    assert raw["dataset_version"] == "1.0.0"
    assert raw["group_count"] == 1
    assert raw["dataset"]["sha256"] == "a" * 64


def test_write_manifest_refuses_existing_output(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "manifest.json"
    output_path.write_text(
        "existing manifest\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ManifestError,
        match="output already exists",
    ):
        write_manifest(
            make_manifest(),
            output_path,
        )

    assert output_path.read_text(encoding="utf-8") == "existing manifest\n"


def test_write_manifest_allows_explicit_overwrite(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "manifest.json"
    output_path.write_text(
        "old manifest\n",
        encoding="utf-8",
    )

    write_manifest(
        make_manifest(),
        output_path,
        overwrite=True,
    )

    raw = json.loads(output_path.read_text(encoding="utf-8"))

    assert raw["dataset_name"] == "test_dataset"
    assert raw["group_count"] == 1
