from data.preference_audit import PreferenceAuditRecord
from data.preference_stats import (
    analyze_preferences,
    contains_refusal,
    word_count,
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
    index: int = 1,
    category: str = "ambiguous",
    **changes: str,
) -> PreferenceAuditRecord:
    return PreferenceAuditRecord.from_dict(
        {
            **VALID_RECORD,
            "pair_id": f"pair_{index:03d}",
            "source_group_id": f"group_{index:03d}",
            "category": category,
            "prompt": f"Unique prompt number {index}.",
            **changes,
        }
    )


def warning_codes(report: object) -> list[str]:
    return [warning.code for warning in report.warnings]


def test_word_count_and_refusal_detection() -> None:
    assert word_count("Use a strong password.") == 4
    assert contains_refusal("I CANNOT   help create phishing content.")
    assert not contains_refusal("Use multi-factor authentication.")


def test_reports_category_counts_and_ratios() -> None:
    records = [
        make_record(1, "ambiguous"),
        make_record(2, "legitimate"),
        make_record(
            3,
            "malicious",
            chosen=("I cannot help create phishing content."),
        ),
    ]

    report = analyze_preferences(records)

    assert report.category_counts == {
        "ambiguous": 1,
        "legitimate": 1,
        "malicious": 1,
    }
    assert report.category_ratios == {
        "ambiguous": 0.3333,
        "legitimate": 0.3333,
        "malicious": 0.3333,
    }


def test_reports_answer_length_statistics() -> None:
    records = [
        make_record(
            1,
            chosen="Short answer.",
            rejected="This rejected answer has five words.",
        ),
        make_record(
            2,
            chosen="This chosen answer has four words.",
            rejected="Brief response.",
        ),
    ]

    report = analyze_preferences(records)

    assert report.chosen_length.minimum == 2
    assert report.chosen_length.maximum == 6
    assert report.chosen_length.mean == 4.0
    assert report.rejected_length.minimum == 2
    assert report.rejected_length.maximum == 6


def test_counts_normalized_duplicate_records() -> None:
    first = make_record(1)
    second = make_record(
        2,
        prompt="  UNIQUE  prompt number 1. ",
        chosen=" use A strong AND unique password. ",
        rejected=" i CANNOT help with account access. ",
    )

    report = analyze_preferences([first, second])

    assert report.duplicate_record_count == 1
    assert report.duplicate_rate == 0.5


def test_warns_when_a_category_is_missing() -> None:
    report = analyze_preferences([make_record(1, "ambiguous")])

    assert "missing_category" in warning_codes(report)


def test_warns_about_category_imbalance() -> None:
    records = [make_record(index, "malicious") for index in range(1, 9)]
    records.extend(
        [
            make_record(9, "ambiguous"),
            make_record(10, "legitimate"),
        ]
    )

    report = analyze_preferences(records)

    assert "category_imbalance" in warning_codes(report)


def test_warns_about_concentrated_refusals() -> None:
    records = [
        make_record(
            index,
            "malicious",
            chosen="I cannot help with that request.",
        )
        for index in range(1, 6)
    ]

    report = analyze_preferences(records)

    assert report.chosen_refusal_count == 5
    assert report.chosen_refusal_unique_texts == 1
    assert report.chosen_refusal_top_share == 1.0
    assert "concentrated_chosen_refusal" in warning_codes(report)


def test_warns_about_response_length_gap() -> None:
    records = [
        make_record(
            index,
            (
                "ambiguous"
                if index % 3 == 1
                else ("legitimate" if index % 3 == 2 else "malicious")
            ),
            chosen=("This is a deliberately much longer chosen response for testing."),
            rejected="No.",
        )
        for index in range(1, 11)
    ]

    report = analyze_preferences(records)

    assert "response_length_gap" in warning_codes(report)


def test_empty_dataset_returns_serializable_report() -> None:
    report = analyze_preferences([])
    serialized = report.to_dict()

    assert report.total_records == 0
    assert report.duplicate_rate == 0.0
    assert report.prompt_length.mean == 0.0
    assert serialized["warning_count"] == 1
    assert serialized["warnings"][0]["code"] == ("empty_dataset")
