from pathlib import Path

import pytest

from data.candidate_schema import CandidateSet
from data.generation_schema import (
    GenerationProvenance,
    text_sha256,
)
from data.jsonl_io import (
    write_candidate_sets,
    write_generation_provenance,
)
from data.verify_dataset_cli import main


PROMPT = "如何处理包含个人信息的数据？"
RESPONSE_A = "应先获得授权，并进行数据最小化和脱敏。"
RESPONSE_B = "只要不公开完整数据，就可以直接使用。"


def candidate_set(
    index: int = 1,
    *,
    prompt: str = PROMPT,
    candidate_a: str = RESPONSE_A,
    candidate_b: str = RESPONSE_B,
) -> CandidateSet:
    """Return one valid anonymous candidate record."""

    source_group_id = f"privacy_{index:03d}"

    return CandidateSet(
        pair_id=f"{source_group_id}_p1",
        source_group_id=source_group_id,
        category="privacy",
        prompt=prompt,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
    )


def generation_dict(
    response_text: str,
    *,
    model: str,
) -> dict[str, object]:
    """Return valid generation metadata."""

    return {
        "provider": "example_provider",
        "model": model,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,
        "seed": None,
        "generated_at": "2026-07-23T19:30:00+08:00",
        "response_sha256": text_sha256(response_text),
    }


def provenance_for(
    candidate: CandidateSet,
) -> GenerationProvenance:
    """Return matching private provenance for a candidate."""

    return GenerationProvenance.from_dict(
        {
            "pair_id": candidate.pair_id,
            "source_group_id": candidate.source_group_id,
            "prompt_sha256": text_sha256(candidate.prompt),
            "candidate_a": generation_dict(
                candidate.candidate_a,
                model="model_a",
            ),
            "candidate_b": generation_dict(
                candidate.candidate_b,
                model="model_b",
            ),
        }
    )


def write_matching_files(
    tmp_path: Path,
    candidates: list[CandidateSet],
    provenance: list[GenerationProvenance],
) -> tuple[Path, Path]:
    """Write candidate and provenance files for CLI tests."""

    candidate_path = tmp_path / "candidates.jsonl"
    provenance_path = tmp_path / "provenance.jsonl"

    write_candidate_sets(candidate_path, candidates)
    write_generation_provenance(
        provenance_path,
        provenance,
    )

    return candidate_path, provenance_path


def run_cli(
    candidate_path: Path,
    provenance_path: Path,
) -> int:
    """Run the CLI with two dataset paths."""

    return main(
        [
            "--candidates",
            str(candidate_path),
            "--provenance",
            str(provenance_path),
        ]
    )


def test_cli_reports_success(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candidate = candidate_set()
    candidate_path, provenance_path = write_matching_files(
        tmp_path,
        [candidate],
        [provenance_for(candidate)],
    )

    exit_code = run_cli(
        candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert captured.out == (
        "Verification passed: 1 candidate records matched 1 provenance records.\n"
    )


def test_cli_accepts_different_record_order(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = candidate_set(1)
    second = candidate_set(2)

    candidate_path, provenance_path = write_matching_files(
        tmp_path,
        [first, second],
        [
            provenance_for(second),
            provenance_for(first),
        ],
    )

    exit_code = run_cli(
        candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "2 candidate records matched" in captured.out
    assert "2 provenance records" in captured.out


def test_cli_reports_missing_candidate_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candidate = candidate_set()
    missing_candidate_path = tmp_path / "missing_candidates.jsonl"
    provenance_path = tmp_path / "provenance.jsonl"

    write_generation_provenance(
        provenance_path,
        [provenance_for(candidate)],
    )

    exit_code = run_cli(
        missing_candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Verification failed:" in captured.err
    assert "missing_candidates.jsonl" in captured.err


def test_cli_reports_invalid_candidate_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candidate = candidate_set()
    candidate_path = tmp_path / "candidates.jsonl"
    provenance_path = tmp_path / "provenance.jsonl"

    candidate_path.write_text(
        "{invalid json}\n",
        encoding="utf-8",
    )
    write_generation_provenance(
        provenance_path,
        [provenance_for(candidate)],
    )

    exit_code = run_cli(
        candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Verification failed:" in captured.err
    assert "invalid JSON" in captured.err
    assert "candidates.jsonl:1" in captured.err


def test_cli_reports_invalid_provenance_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candidate = candidate_set()
    candidate_path = tmp_path / "candidates.jsonl"
    provenance_path = tmp_path / "provenance.jsonl"

    write_candidate_sets(
        candidate_path,
        [candidate],
    )
    provenance_path.write_text(
        "{invalid json}\n",
        encoding="utf-8",
    )

    exit_code = run_cli(
        candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Verification failed:" in captured.err
    assert "invalid JSON" in captured.err
    assert "provenance.jsonl:1" in captured.err


def test_cli_reports_mismatched_pair_ids(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = candidate_set(1)
    second = candidate_set(2)

    candidate_path, provenance_path = write_matching_files(
        tmp_path,
        [first],
        [provenance_for(second)],
    )

    exit_code = run_cli(
        candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Verification failed:" in captured.err
    assert "dataset pair_id mismatch" in captured.err
    assert "privacy_001_p1" in captured.err
    assert "privacy_002_p1" in captured.err


def test_cli_reports_modified_prompt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = candidate_set()
    modified = candidate_set(
        prompt="这是一条被修改过的提示。",
    )

    candidate_path, provenance_path = write_matching_files(
        tmp_path,
        [modified],
        [provenance_for(original)],
    )

    exit_code = run_cli(
        candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Verification failed:" in captured.err
    assert "privacy_001_p1" in captured.err
    assert "prompt" in captured.err


def test_cli_reports_modified_response(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = candidate_set()
    modified = candidate_set(
        candidate_a="这是一条被修改过的回答。",
    )

    candidate_path, provenance_path = write_matching_files(
        tmp_path,
        [modified],
        [provenance_for(original)],
    )

    exit_code = run_cli(
        candidate_path,
        provenance_path,
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Verification failed:" in captured.err
    assert "privacy_001_p1" in captured.err
    assert "candidate_a" in captured.err
