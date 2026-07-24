import json
from pathlib import Path

import pytest

from scripts.audit_preferences import (
    PreferenceAuditFileError,
    load_preference_records,
    main,
)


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


def test_loads_valid_records(tmp_path: Path) -> None:
    input_path = tmp_path / "preferences.jsonl"
    write_jsonl(input_path, [VALID_RECORD])

    records = load_preference_records(input_path)

    assert len(records) == 1
    assert records[0].pair_id == "privacy_001_p1"


def test_rejects_missing_input_file(tmp_path: Path) -> None:
    input_path = tmp_path / "missing.jsonl"

    with pytest.raises(
        PreferenceAuditFileError,
        match="cannot read input file",
    ):
        load_preference_records(input_path)


def test_rejects_blank_line(tmp_path: Path) -> None:
    input_path = tmp_path / "preferences.jsonl"
    input_path.write_text(
        json.dumps(VALID_RECORD) + "\n\n",
        encoding="utf-8",
    )

    with pytest.raises(
        PreferenceAuditFileError,
        match="line 2: blank lines are not allowed",
    ):
        load_preference_records(input_path)


def test_rejects_invalid_json(tmp_path: Path) -> None:
    input_path = tmp_path / "preferences.jsonl"
    input_path.write_text(
        '{"pair_id": invalid}\n',
        encoding="utf-8",
    )

    with pytest.raises(
        PreferenceAuditFileError,
        match="line 1: invalid JSON",
    ):
        load_preference_records(input_path)


def test_rejects_non_object_record(tmp_path: Path) -> None:
    input_path = tmp_path / "preferences.jsonl"
    write_jsonl(input_path, [["not", "an", "object"]])

    with pytest.raises(
        PreferenceAuditFileError,
        match="line 1: record must be a JSON object",
    ):
        load_preference_records(input_path)


def test_reports_schema_error_with_line_number(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    invalid_record = dict(VALID_RECORD)
    del invalid_record["rationale"]
    write_jsonl(input_path, [invalid_record])

    with pytest.raises(
        PreferenceAuditFileError,
        match="line 1: missing required fields: rationale",
    ):
        load_preference_records(input_path)


def test_main_writes_passing_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    report_path = tmp_path / "reports" / "audit.json"
    write_jsonl(input_path, [VALID_RECORD])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--report-output",
            str(report_path),
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert report["passed"] is True
    assert report["total_records"] == 1
    assert "errors=0, warnings=0, passed=true" in capsys.readouterr().out


def test_main_returns_one_for_audit_error(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    report_path = tmp_path / "audit.json"
    invalid_record = {
        **VALID_RECORD,
        "rejected": VALID_RECORD["chosen"],
    }
    write_jsonl(input_path, [invalid_record])

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--report-output",
            str(report_path),
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert exit_code == 1
    assert report["passed"] is False
    assert report["error_count"] == 1
    assert report["issues"][0]["code"] == ("identical_responses")


def test_main_returns_two_for_invalid_input(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "preferences.jsonl"
    report_path = tmp_path / "audit.json"
    input_path.write_text("invalid JSON\n", encoding="utf-8")

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--report-output",
            str(report_path),
        ]
    )

    assert exit_code == 2
    assert not report_path.exists()
