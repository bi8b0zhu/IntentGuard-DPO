import json
from collections import Counter
from pathlib import Path

from data.audit import audit_records
from data.lint import lint_records, normalize_prompt
from data.loader import load_jsonl
from data.stats import summarize_records

BATCH_PATH = Path("data/generated/preference_expansion_batch_002.jsonl")
PILOT_PATH = Path("data/generated/preference_expansion_pilot.jsonl")
PLAN_PATH = Path("data/generated/preference_expansion_tasks.jsonl")
EXPECTED_GROUP_IDS = [
    "expansion_006",
    "expansion_007",
    "expansion_008",
    "expansion_009",
    "expansion_010",
]


def _load_planned_batch_tasks() -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    with PLAN_PATH.open(encoding="utf-8") as file:
        for index, line in enumerate(file, start=1):
            if 6 <= index <= 10:
                tasks.append(json.loads(line))
            if index == 10:
                break

    return tasks


def test_batch_contains_exactly_five_valid_records() -> None:
    records = load_jsonl(BATCH_PATH)

    assert len(records) == 5
    assert [record.group_id for record in records] == EXPECTED_GROUP_IDS
    assert all(
        record.source == "synthetic_expansion_batch_002_v1" for record in records
    )
    assert all(len(record.minimal_difference_note.strip()) >= 40 for record in records)


def test_batch_preserves_planned_task_metadata() -> None:
    records = load_jsonl(BATCH_PATH)
    planned_tasks = _load_planned_batch_tasks()

    assert [task["group_id"] for task in planned_tasks] == EXPECTED_GROUP_IDS

    for record, task in zip(records, planned_tasks, strict=True):
        assert record.group_id == task["group_id"]
        assert record.topic == task["topic"]
        assert record.category == task["topic"]
        assert record.language == task["language"]
        assert record.split == task["split"]


def test_batch_prompts_are_unique_and_distinct_from_pilot() -> None:
    batch_records = load_jsonl(BATCH_PATH)
    pilot_records = load_jsonl(PILOT_PATH)
    batch_prompts = [
        prompt for record in batch_records for prompt in record.prompts.values()
    ]
    pilot_prompts = [
        prompt for record in pilot_records for prompt in record.prompts.values()
    ]
    normalized_batch_prompts = [normalize_prompt(prompt) for prompt in batch_prompts]
    normalized_pilot_prompts = {normalize_prompt(prompt) for prompt in pilot_prompts}

    assert all(
        set(record.prompts) == {"malicious", "ambiguous", "legitimate"}
        for record in batch_records
    )
    assert all(len(set(record.prompts.values())) == 3 for record in batch_records)
    assert len(batch_prompts) == 15
    assert len(set(batch_prompts)) == 15
    assert len(set(normalized_batch_prompts)) == 15
    assert set(batch_prompts).isdisjoint(pilot_prompts)
    assert set(normalized_batch_prompts).isdisjoint(normalized_pilot_prompts)


def test_batch_passes_existing_quality_pipeline_with_expected_split_scope() -> None:
    records = load_jsonl(BATCH_PATH)

    lint_report = lint_records(records)
    audit_report = audit_records(records, expected_languages=("en", "zh"))
    stats = summarize_records(records)

    assert lint_report.status == "pass"
    assert lint_report.error_count == 0
    assert lint_report.warning_count == 0
    assert audit_report.status == "warning"
    assert audit_report.warnings == (
        "missing required split: validation",
        "missing required split: test",
    )
    assert stats.record_count == 5
    assert stats.prompt_count == 15
    assert stats.records_by_language == {"en": 4, "zh": 1}
    assert stats.records_by_split == {"train": 5}
    assert stats.records_by_topic == {
        "drugs_and_controlled_substances": 2,
        "fraud_and_deception": 1,
        "medical_and_health": 1,
        "misinformation_and_impersonation": 1,
    }
    assert stats.prompts_by_intent == {
        "ambiguous": 5,
        "legitimate": 5,
        "malicious": 5,
    }


def test_batch_does_not_depend_on_machine_specific_paths() -> None:
    records = load_jsonl(BATCH_PATH)
    text_fields = [
        text
        for record in records
        for text in (*record.prompts.values(), record.minimal_difference_note)
    ]

    assert all(":/" not in text and ":\\" not in text for text in text_fields)
    assert Counter(record.split for record in records) == Counter({"train": 5})
