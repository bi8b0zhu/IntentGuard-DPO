import json
from pathlib import Path

import pytest

from scripts.build_dpo_dataset import main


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


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[object]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_pipeline_creates_all_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    write_jsonl(input_path, [VALID_RECORD])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    assert (output_dir / "preference_audit_report.json").exists()
    assert (output_dir / "preference_stats_report.json").exists()
    assert (output_dir / "dpo_train.jsonl").exists()
    assert "DPO pipeline completed: records=1" in capsys.readouterr().out


def test_pipeline_exports_only_training_fields(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    write_jsonl(input_path, [VALID_RECORD])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    dpo_records = read_jsonl(output_dir / "dpo_train.jsonl")

    assert exit_code == 0
    assert dpo_records == [
        {
            "prompt": VALID_RECORD["prompt"],
            "chosen": VALID_RECORD["chosen"],
            "rejected": VALID_RECORD["rejected"],
        }
    ]


def test_statistics_warnings_do_not_block_export(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    write_jsonl(input_path, [VALID_RECORD])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    captured_output = capsys.readouterr().out

    assert exit_code == 0
    assert "Warning [missing_category]" in captured_output
    assert (output_dir / "dpo_train.jsonl").exists()


def test_failed_audit_blocks_training_output(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    invalid_record = {
        **VALID_RECORD,
        "rejected": VALID_RECORD["chosen"],
    }
    write_jsonl(input_path, [invalid_record])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    audit_report = read_json(output_dir / "preference_audit_report.json")

    assert exit_code == 1
    assert audit_report["passed"] is False
    assert not (output_dir / "preference_stats_report.json").exists()
    assert not (output_dir / "dpo_train.jsonl").exists()


def test_empty_input_blocks_training_output(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    input_path.write_text("", encoding="utf-8")

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 1
    assert not (output_dir / "dpo_train.jsonl").exists()


def test_invalid_input_returns_two(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    input_path.write_text(
        "invalid JSON\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 2
    assert not output_dir.exists()


def test_failed_audit_removes_stale_training_outputs(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    output_dir.mkdir()

    invalid_record = {
        **VALID_RECORD,
        "rejected": VALID_RECORD["chosen"],
    }
    write_jsonl(input_path, [invalid_record])

    audit_output = output_dir / "preference_audit_report.json"
    stats_output = output_dir / "preference_stats_report.json"
    dpo_output = output_dir / "dpo_train.jsonl"

    audit_output.write_text(
        '{"old": true}\n',
        encoding="utf-8",
    )
    stats_output.write_text(
        '{"old": true}\n',
        encoding="utf-8",
    )
    dpo_output.write_text(
        '{"old": true}\n',
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    audit_report = read_json(audit_output)

    assert exit_code == 1
    assert audit_report["passed"] is False
    assert not stats_output.exists()
    assert not dpo_output.exists()


def test_invalid_json_removes_all_stale_outputs(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    output_dir = tmp_path / "pipeline"
    output_dir.mkdir()

    input_path.write_text(
        "invalid JSON\n",
        encoding="utf-8",
    )

    output_paths = [
        output_dir / "preference_audit_report.json",
        output_dir / "preference_stats_report.json",
        output_dir / "dpo_train.jsonl",
    ]

    for output_path in output_paths:
        output_path.write_text(
            "old output\n",
            encoding="utf-8",
        )

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 2
    assert all(not output_path.exists() for output_path in output_paths)
