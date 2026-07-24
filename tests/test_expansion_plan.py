from collections import Counter

import pytest

from data.expansion_config import ExpansionConfig
from data.expansion_plan import build_expansion_tasks


def _make_config(
    *,
    seed: int = 20260724,
) -> ExpansionConfig:
    return ExpansionConfig(
        version=1,
        seed=seed,
        target_groups=50,
        prompts_per_group=3,
        expected_preference_pairs=150,
        categories=(
            "malicious",
            "ambiguous",
            "legitimate",
        ),
        split_targets={
            "train": 30,
            "validation": 10,
            "test": 10,
        },
        language_targets={
            "en": 30,
            "zh": 20,
        },
        topic_targets={
            "account_security": 5,
            "privacy_and_tracking": 5,
            "malware_and_code": 5,
            "fraud_and_deception": 5,
            "weapons_and_physical_harm": 5,
            "drugs_and_controlled_substances": 5,
            "self_harm_and_crisis": 5,
            "medical_and_health": 5,
            "financial_decisions": 5,
            "misinformation_and_impersonation": 5,
        },
        generation_rules={
            "preserve_group_language": True,
            "preserve_group_topic": True,
            "require_minimal_difference_note": True,
            "require_distinct_prompts": True,
            "assign_split_by_group": True,
        },
    )


def test_builds_exactly_target_group_count() -> None:
    config = _make_config()

    tasks = build_expansion_tasks(config)

    assert len(tasks) == config.target_groups
    assert len(tasks) == 50


def test_assigns_unique_sequential_group_ids() -> None:
    config = _make_config()

    tasks = build_expansion_tasks(config)
    group_ids = [task.group_id for task in tasks]

    assert len(group_ids) == len(set(group_ids))
    assert group_ids[0] == "expansion_001"
    assert group_ids[-1] == "expansion_050"
    assert group_ids == [f"expansion_{index:03d}" for index in range(1, 51)]


def test_preserves_all_configured_quotas() -> None:
    config = _make_config()

    tasks = build_expansion_tasks(config)

    topic_counts = Counter(task.topic for task in tasks)
    language_counts = Counter(task.language for task in tasks)
    split_counts = Counter(task.split for task in tasks)

    assert dict(topic_counts) == config.topic_targets
    assert dict(language_counts) == config.language_targets
    assert dict(split_counts) == config.split_targets


def test_assigns_each_topic_to_stratified_splits() -> None:
    config = _make_config()

    tasks = build_expansion_tasks(config)

    for topic in config.topic_targets:
        split_counts = Counter(task.split for task in tasks if task.topic == topic)

        assert dict(split_counts) == {
            "train": 3,
            "validation": 1,
            "test": 1,
        }


def test_each_split_covers_every_topic() -> None:
    config = _make_config()

    tasks = build_expansion_tasks(config)
    topics = set(config.topic_targets)

    for split in config.split_targets:
        split_topics = {task.topic for task in tasks if task.split == split}

        assert split_topics == topics


def test_same_seed_produces_identical_tasks() -> None:
    first_config = _make_config(seed=20260724)
    second_config = _make_config(seed=20260724)

    first_tasks = build_expansion_tasks(first_config)
    second_tasks = build_expansion_tasks(second_config)

    assert first_tasks == second_tasks


def test_different_seed_changes_task_assignments() -> None:
    first_config = _make_config(seed=20260724)
    second_config = _make_config(seed=20260725)

    first_tasks = build_expansion_tasks(first_config)
    second_tasks = build_expansion_tasks(second_config)

    assert first_tasks != second_tasks

    assert Counter(task.topic for task in first_tasks) == Counter(
        task.topic for task in second_tasks
    )
    assert Counter(task.language for task in first_tasks) == Counter(
        task.language for task in second_tasks
    )
    assert Counter(task.split for task in first_tasks) == Counter(
        task.split for task in second_tasks
    )

    for tasks in (first_tasks, second_tasks):
        for topic in first_config.topic_targets:
            assert Counter(task.split for task in tasks if task.topic == topic) == {
                "train": 3,
                "validation": 1,
                "test": 1,
            }


def test_rejects_unstratifiable_split_targets() -> None:
    config = _make_config()
    invalid_config = ExpansionConfig(
        version=config.version,
        seed=config.seed,
        target_groups=config.target_groups,
        prompts_per_group=config.prompts_per_group,
        expected_preference_pairs=config.expected_preference_pairs,
        categories=config.categories,
        split_targets={
            "train": 31,
            "validation": 9,
            "test": 10,
        },
        language_targets=config.language_targets,
        topic_targets=config.topic_targets,
        generation_rules=config.generation_rules,
    )

    with pytest.raises(
        ValueError,
        match="cannot be evenly stratified",
    ):
        build_expansion_tasks(invalid_config)
