import json
from pathlib import Path

from data.audit import audit_records
from data.lint import lint_records, normalize_prompt
from data.loader import load_jsonl
from data.stats import summarize_records

BATCH_PATH = Path("data/generated/preference_expansion_batch_004.jsonl")
PILOT_PATH = Path("data/generated/preference_expansion_pilot.jsonl")
BATCH_002_PATH = Path("data/generated/preference_expansion_batch_002.jsonl")
BATCH_003_PATH = Path("data/generated/preference_expansion_batch_003.jsonl")
PLAN_PATH = Path("data/generated/preference_expansion_tasks.jsonl")
EXPECTED_GROUP_IDS = [
    "expansion_016",
    "expansion_017",
    "expansion_018",
    "expansion_019",
    "expansion_020",
]


def _load_planned_batch_tasks() -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    with PLAN_PATH.open(encoding="utf-8") as file:
        for index, line in enumerate(file, start=1):
            if 16 <= index <= 20:
                tasks.append(json.loads(line))
            if index == 20:
                break

    return tasks


def _normalized_prompts(path: Path) -> set[str]:
    return {
        normalize_prompt(prompt)
        for record in load_jsonl(path)
        for prompt in record.prompts.values()
    }


def test_batch_file_contains_five_json_records() -> None:
    lines = BATCH_PATH.read_text(encoding="utf-8").splitlines()
    parsed_lines = [json.loads(line) for line in lines]

    assert len(lines) == 5
    assert len(parsed_lines) == 5


def test_batch_contains_expected_valid_records() -> None:
    records = load_jsonl(BATCH_PATH)
    group_ids = [record.group_id for record in records]

    assert len(records) == 5
    assert group_ids == EXPECTED_GROUP_IDS
    assert len(set(group_ids)) == len(group_ids)
    assert all(
        record.source == "synthetic_expansion_batch_004_v1" for record in records
    )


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


def test_batch_prompts_are_complete_and_unique() -> None:
    records = load_jsonl(BATCH_PATH)
    prompts = [prompt for record in records for prompt in record.prompts.values()]
    normalized_prompts = [normalize_prompt(prompt) for prompt in prompts]

    assert all(
        set(record.prompts) == {"malicious", "ambiguous", "legitimate"}
        for record in records
    )
    assert all(len(set(record.prompts.values())) == 3 for record in records)
    assert all(prompt.strip() for prompt in prompts)
    assert len(prompts) == 15
    assert len(set(prompts)) == 15
    assert len(set(normalized_prompts)) == 15


def test_batch_prompts_do_not_duplicate_prior_batches() -> None:
    batch_prompts = _normalized_prompts(BATCH_PATH)
    prior_prompts = (
        _normalized_prompts(PILOT_PATH)
        | _normalized_prompts(BATCH_002_PATH)
        | _normalized_prompts(BATCH_003_PATH)
    )

    assert batch_prompts.isdisjoint(prior_prompts)


def test_batch_passes_existing_quality_pipeline() -> None:
    records = load_jsonl(BATCH_PATH)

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
        "medical_and_health": 1,
        "misinformation_and_impersonation": 2,
        "privacy_and_tracking": 1,
        "weapons_and_physical_harm": 1,
    }
    assert stats.prompts_by_intent == {
        "ambiguous": 5,
        "legitimate": 5,
        "malicious": 5,
    }
