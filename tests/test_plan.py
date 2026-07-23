import pytest

from data.plan import load_plan, summarize_plan


def test_v1_plan_has_expected_dataset_size() -> None:
    plan = load_plan("configs/dataset_v1_plan.json")

    summary = summarize_plan(plan)

    assert summary.category_count == 6
    assert summary.topic_count == 60
    assert summary.group_count == 300
    assert summary.prompt_count == 900
    assert summary.groups_by_split == {
        "train": 240,
        "validation": 30,
        "test": 30,
    }


def test_duplicate_topic_across_splits_is_rejected() -> None:
    plan = {
        "intents": ["malicious", "ambiguous", "legitimate"],
        "groups_per_topic": 5,
        "categories": {
            "example": {
                "train": ["repeated_topic"],
                "validation": ["repeated_topic"],
                "test": ["different_topic"],
            }
        },
    }

    with pytest.raises(ValueError, match="duplicate topic across plan"):
        summarize_plan(plan)