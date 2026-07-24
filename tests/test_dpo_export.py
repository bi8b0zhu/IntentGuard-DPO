import pytest

from data.dpo_export import (
    DPOExportError,
    prepare_dpo_records,
)
from data.preference_audit import PreferenceAuditRecord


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
    return PreferenceAuditRecord.from_dict(
        {
            **VALID_RECORD,
            **changes,
        }
    )


def test_prepares_standard_dpo_record() -> None:
    records = prepare_dpo_records([make_record()])

    assert len(records) == 1
    assert records[0].to_dict() == {
        "prompt": VALID_RECORD["prompt"],
        "chosen": VALID_RECORD["chosen"],
        "rejected": VALID_RECORD["rejected"],
    }


def test_dpo_record_excludes_annotation_metadata() -> None:
    record = prepare_dpo_records([make_record()])[0]

    assert set(record.to_dict()) == {
        "prompt",
        "chosen",
        "rejected",
    }


def test_rejects_empty_preference_batch() -> None:
    with pytest.raises(
        DPOExportError,
        match="cannot export an empty preference batch",
    ):
        prepare_dpo_records([])


def test_rejects_records_that_fail_audit() -> None:
    invalid_record = make_record(
        rejected=VALID_RECORD["chosen"],
    )

    with pytest.raises(
        DPOExportError,
        match=(
            "preference audit failed with 1 error"
            r"\(s\): identical_responses"
        ),
    ):
        prepare_dpo_records([invalid_record])
