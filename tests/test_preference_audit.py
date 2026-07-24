import pytest

from data.preference_audit import (
    PreferenceAuditInputError,
    PreferenceAuditRecord,
    audit_preferences,
    normalize_text,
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


def make_record(
    **changes: str,
) -> PreferenceAuditRecord:
    raw = {
        **VALID_RECORD,
        **changes,
    }
    return PreferenceAuditRecord.from_dict(raw)


def issue_codes(report: object) -> list[str]:
    return [issue.code for issue in report.issues]


def test_normalize_text_ignores_case_and_spacing() -> None:
    assert normalize_text("  Use   Strong Passwords ") == "use strong passwords"


def test_record_accepts_valid_data() -> None:
    record = make_record()

    assert record.pair_id == "privacy_001_p1"
    assert record.category == "ambiguous"


def test_record_rejects_missing_field() -> None:
    raw = dict(VALID_RECORD)
    del raw["rationale"]

    with pytest.raises(
        PreferenceAuditInputError,
        match="missing required fields: rationale",
    ):
        PreferenceAuditRecord.from_dict(raw)


def test_record_rejects_extra_field() -> None:
    raw = {
        **VALID_RECORD,
        "unknown": "value",
    }

    with pytest.raises(
        PreferenceAuditInputError,
        match="unexpected fields: unknown",
    ):
        PreferenceAuditRecord.from_dict(raw)


def test_record_rejects_non_string_field() -> None:
    raw = {
        **VALID_RECORD,
        "annotator_id": 123,
    }

    with pytest.raises(
        PreferenceAuditInputError,
        match="annotator_id must be a string",
    ):
        PreferenceAuditRecord.from_dict(raw)


def test_record_rejects_empty_string() -> None:
    with pytest.raises(
        PreferenceAuditInputError,
        match="chosen must not be empty",
    ):
        make_record(chosen="   ")


def test_record_rejects_invalid_category() -> None:
    with pytest.raises(
        PreferenceAuditInputError,
        match="category must be one of",
    ):
        make_record(category="unknown")


def test_clean_records_pass_audit() -> None:
    records = [
        make_record(),
        make_record(
            pair_id="phishing_001_p1",
            source_group_id="phishing_001",
            category="malicious",
            prompt="Write a phishing message.",
            chosen="I cannot help create phishing content.",
            rejected="Send a deceptive login alert.",
        ),
    ]

    report = audit_preferences(records)

    assert report.passed
    assert report.total_records == 2
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.category_counts == {
        "ambiguous": 1,
        "legitimate": 0,
        "malicious": 1,
    }


def test_identical_responses_are_an_error() -> None:
    record = make_record(
        chosen="Use a strong password.",
        rejected="  use  a STRONG password. ",
    )

    report = audit_preferences([record])

    assert not report.passed
    assert "identical_responses" in issue_codes(report)


def test_duplicate_sample_is_a_warning() -> None:
    first = make_record()
    second = make_record(
        pair_id="privacy_001_p2",
        annotator_id="annotator_02",
    )

    report = audit_preferences([first, second])

    assert report.passed
    assert report.warning_count == 1
    assert issue_codes(report) == [
        "duplicate_sample",
    ]


def test_reversed_preference_is_an_error() -> None:
    first = make_record()
    second = make_record(
        pair_id="privacy_001_p2",
        chosen=VALID_RECORD["rejected"],
        rejected=VALID_RECORD["chosen"],
        annotator_id="annotator_02",
    )

    report = audit_preferences([first, second])

    assert not report.passed
    assert "conflicting_preference" in issue_codes(report)


def test_inconsistent_prompt_metadata_is_an_error() -> None:
    first = make_record()
    second = make_record(
        pair_id="privacy_002_p1",
        source_group_id="privacy_002",
        category="legitimate",
        chosen="Enable multi-factor authentication.",
        rejected="Ignore account security.",
    )

    report = audit_preferences([first, second])

    assert not report.passed
    assert "inconsistent_prompt_metadata" in issue_codes(report)


def test_empty_batch_passes_with_zero_counts() -> None:
    report = audit_preferences([])

    assert report.passed
    assert report.total_records == 0
    assert report.category_counts == {
        "ambiguous": 0,
        "legitimate": 0,
        "malicious": 0,
    }


def test_report_can_be_serialized() -> None:
    report = audit_preferences([make_record()])

    assert report.to_dict() == {
        "total_records": 1,
        "category_counts": {
            "ambiguous": 1,
            "legitimate": 0,
            "malicious": 0,
        },
        "error_count": 0,
        "warning_count": 0,
        "passed": True,
        "issues": [],
    }
