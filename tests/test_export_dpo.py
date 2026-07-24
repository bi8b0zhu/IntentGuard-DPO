import json
from pathlib import Path

import pytest

from scripts.export_dpo import main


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


def read_jsonl(path: Path) -> list[object]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_main_exports_dpo_jsonl(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "exports" / "dpo.jsonl"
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
    assert read_jsonl(output_path) == [
        {
            "prompt": VALID_RECORD["prompt"],
            "chosen": VALID_RECORD["chosen"],
            "rejected": VALID_RECORD["rejected"],
        }
    ]
    assert "DPO export completed: records=1" in capsys.readouterr().out


def test_main_creates_output_parent_directory(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "nested" / "dpo.jsonl"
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


def test_main_blocks_failed_audit(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "dpo.jsonl"
    invalid_record = {
        **VALID_RECORD,
        "rejected": VALID_RECORD["chosen"],
    }
    write_jsonl(input_path, [invalid_record])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 1
    assert not output_path.exists()


def test_main_blocks_empty_input(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "dpo.jsonl"
    input_path.write_text("", encoding="utf-8")

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 1
    assert not output_path.exists()


def test_main_returns_two_for_invalid_input(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_path = tmp_path / "dpo.jsonl"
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
