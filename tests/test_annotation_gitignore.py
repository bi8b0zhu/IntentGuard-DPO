import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def is_ignored(relative_path: str) -> bool:
    result = subprocess.run(
        [
            "git",
            "check-ignore",
            "--quiet",
            "--no-index",
            "--",
            relative_path,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode not in {0, 1}:
        raise AssertionError(f"git check-ignore failed: {result.stderr.strip()}")

    return result.returncode == 0


def test_private_annotation_paths_are_ignored() -> None:
    private_paths = [
        "data/private_annotations/example.jsonl",
        "data/annotation_results/example.jsonl",
        "outputs/annotation_demo/example.jsonl",
        "outputs/annotation_runs/example.jsonl",
    ]

    for path in private_paths:
        assert is_ignored(path), f"sensitive or generated path is not ignored: {path}"


def test_demo_annotation_files_are_trackable() -> None:
    demo_paths = [
        "data/demo_annotations/candidates.jsonl",
        "data/demo_annotations/mappings.jsonl",
        "data/demo_annotations/results.jsonl",
    ]

    for path in demo_paths:
        assert not is_ignored(path), (
            f"demonstration file is unexpectedly ignored: {path}"
        )
