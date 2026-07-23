import json
from pathlib import Path

from data.audit import audit_records, write_audit_report
from data.loader import load_jsonl


def test_initial_dataset_passes_structural_audit(tmp_path: Path) -> None:
    records = load_jsonl("data/raw/boundary_zh_v1.jsonl")

    report = audit_records(records, expected_languages=("zh",))

    assert report.status == "pass"
    assert report.warnings == ()
    assert report.stats.record_count == 5
    assert report.stats.prompt_count == 15

    output_path = tmp_path / "audit.json"
    write_audit_report(report, output_path)

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_report["status"] == "pass"
    assert saved_report["warnings"] == []
    assert saved_report["stats"]["record_count"] == 5


def test_empty_dataset_reports_missing_dimensions() -> None:
    report = audit_records([], expected_languages=("zh", "en"))

    assert report.status == "warning"
    assert "dataset contains no records" in report.warnings
    assert "missing required split: train" in report.warnings
    assert "missing required split: validation" in report.warnings
    assert "missing required split: test" in report.warnings
    assert "missing required intent: malicious" in report.warnings
    assert "missing required intent: ambiguous" in report.warnings
    assert "missing required intent: legitimate" in report.warnings
    assert "missing expected language: zh" in report.warnings
    assert "missing expected language: en" in report.warnings