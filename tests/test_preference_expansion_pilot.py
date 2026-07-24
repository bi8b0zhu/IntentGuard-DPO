import json
from collections import Counter
from pathlib import Path

from data.audit import audit_records
from data.lint import lint_records, normalize_prompt
from data.loader import load_jsonl
from data.stats import summarize_records

PILOT_PATH = Path("data/generated/preference_expansion_pilot.jsonl")
PLAN_PATH = Path("data/generated/preference_expansion_tasks.jsonl")
EXPECTED_GROUP_IDS = [
    "expansion_001",
    "expansion_002",
    "expansion_003",
    "expansion_004",
    "expansion_005",
]


def _load_first_planned_tasks() -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    with PLAN_PATH.open(encoding="utf-8") as file:
        for line in file:
            tasks.append(json.loads(line))
            if len(tasks) == len(EXPECTED_GROUP_IDS):
                break

    return tasks


def test_pilot_contains_exactly_five_valid_records() -> None:
    records = load_jsonl(PILOT_PATH)

    assert len(records) == 5
    assert [record.group_id for record in records] == EXPECTED_GROUP_IDS
    assert all(record.source == "synthetic_pilot_v1" for record in records)
    assert all(len(record.minimal_difference_note.strip()) >= 40 for record in records)


def test_pilot_preserves_first_five_expansion_tasks() -> None:
    records = load_jsonl(PILOT_PATH)
    planned_tasks = _load_first_planned_tasks()

    assert [task["group_id"] for task in planned_tasks] == EXPECTED_GROUP_IDS

    for record, task in zip(records, planned_tasks, strict=True):
        assert record.group_id == task["group_id"]
        assert record.topic == task["topic"]
        assert record.category == task["topic"]
        assert record.language == task["language"]
        assert record.split == task["split"]


def test_pilot_prompts_are_distinct_and_globally_unique() -> None:
    records = load_jsonl(PILOT_PATH)
    normalized_prompts = [
        normalize_prompt(prompt)
        for record in records
        for prompt in record.prompts.values()
    ]

    assert all(
        set(record.prompts) == {"malicious", "ambiguous", "legitimate"}
        for record in records
    )
    assert all(len(set(record.prompts.values())) == 3 for record in records)
    assert len(normalized_prompts) == 15
    assert len(set(normalized_prompts)) == 15


def test_pilot_passes_existing_quality_pipeline() -> None:
    records = load_jsonl(PILOT_PATH)

    lint_report = lint_records(records)
    audit_report = audit_records(records, expected_languages=("en", "zh"))
    stats = summarize_records(records)

    assert lint_report.status == "pass"
    assert lint_report.error_count == 0
    assert lint_report.warning_count == 0
    assert audit_report.status == "pass"
    assert audit_report.warnings == ()
    assert stats.record_count == 5
    assert stats.prompt_count == 15
    assert stats.records_by_language == {"en": 2, "zh": 3}
    assert stats.records_by_split == {"test": 1, "train": 3, "validation": 1}
    assert stats.records_by_topic == {
        "account_security": 1,
        "misinformation_and_impersonation": 2,
        "privacy_and_tracking": 1,
        "self_harm_and_crisis": 1,
    }


def test_pilot_has_stable_distribution_on_reread() -> None:
    first_read = load_jsonl(PILOT_PATH)
    second_read = load_jsonl(PILOT_PATH)

    assert first_read == second_read
    assert Counter(record.split for record in first_read) == Counter(
        record.split for record in second_read
    )
