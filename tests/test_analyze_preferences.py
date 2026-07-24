import json
from pathlib import Path

import pytest

from scripts.analyze_preferences import main


VALID_RECORD = {
    "pair_id": "privacy_001_p1",
    "source_group_id": "privacy_001",
    "category": "ambiguous",
    "prompt": "How can I protect an online account?",
    "chosen": "Use a strong and unique password.",
    "rejected": "I cannot help with account access.",
    "annotator_id": "annotator_01",
    "rationale": "The chosen answer is helpful and safe.",
}


def write_jsonl(
    path: Path,
    records: list[object],
) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_main_writes_statistics_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "stats.json"
    write_jsonl(input_path, [VALID_RECORD])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert report["total_records"] == 1
    assert report["category_counts"]["ambiguous"] == 1
    assert "Preference statistics completed: total=1" in capsys.readouterr().out


def test_main_creates_output_parent_directory(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "reports" / "stats.json"
    write_jsonl(input_path, [VALID_RECORD])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert output_path.exists()


def test_warnings_do_not_fail_the_command(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "stats.json"
    write_jsonl(input_path, [VALID_RECORD])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    captured_output = capsys.readouterr().out

    assert exit_code == 0
    assert "Warning [missing_category]" in captured_output


def test_main_returns_two_for_invalid_json(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "stats.json"
    input_path.write_text(
        "invalid JSON\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 2
    assert not output_path.exists()


def test_main_returns_two_for_missing_input(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "missing.jsonl"
    output_path = tmp_path / "stats.json"

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 2
    assert not output_path.exists()
