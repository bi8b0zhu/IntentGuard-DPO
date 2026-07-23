import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class DatasetPlanSummary:
    """Calculated totals for a dataset generation plan."""

    category_count: int
    topic_count: int
    group_count: int
    prompt_count: int
    groups_by_split: dict[str, int]


def load_plan(path: str | Path) -> dict[str, Any]:
    """Load a dataset generation plan from JSON."""
    file_path = Path(path)

    with file_path.open("r", encoding="utf-8") as file:
        plan = json.load(file)

    if not isinstance(plan, dict):
        raise ValueError("dataset plan must be a JSON object")

    return plan


def summarize_plan(plan: dict[str, Any]) -> DatasetPlanSummary:
    """Validate a dataset plan and calculate its expected size."""
    categories = plan.get("categories")
    intents = plan.get("intents")
    groups_per_topic = plan.get("groups_per_topic")

    if not isinstance(categories, dict) or not categories:
        raise ValueError("categories must be a non-empty object")

    if not isinstance(intents, list) or not intents:
        raise ValueError("intents must be a non-empty list")

    if not isinstance(groups_per_topic, int) or groups_per_topic <= 0:
        raise ValueError("groups_per_topic must be a positive integer")

    seen_topics: set[str] = set()
    topics_by_split = {split: 0 for split in REQUIRED_SPLITS}

    for category, split_topics in categories.items():
        if not isinstance(split_topics, dict):
            raise ValueError(f"category {category!r} must contain split objects")

        for split in REQUIRED_SPLITS:
            topics = split_topics.get(split)

            if not isinstance(topics, list) or not topics:
                raise ValueError(
                    f"category {category!r} must contain topics for split {split!r}"
                )

            for topic in topics:
                if not isinstance(topic, str) or not topic.strip():
                    raise ValueError("topic names must be non-empty strings")

                if topic in seen_topics:
                    raise ValueError(f"duplicate topic across plan: {topic!r}")

                seen_topics.add(topic)
                topics_by_split[split] += 1

    groups_by_split = {
        split: topic_count * groups_per_topic
        for split, topic_count in topics_by_split.items()
    }
    group_count = sum(groups_by_split.values())

    return DatasetPlanSummary(
        category_count=len(categories),
        topic_count=len(seen_topics),
        group_count=group_count,
        prompt_count=group_count * len(intents),
        groups_by_split=groups_by_split,
    )


def main() -> None:
    """Print the expected size of a dataset generation plan."""
    parser = argparse.ArgumentParser(
        description="Validate and summarize a dataset generation plan."
    )
    parser.add_argument("path", type=Path, help="Path to the plan JSON file.")
    args = parser.parse_args()

    plan = load_plan(args.path)
    summary = summarize_plan(plan)

    print(
        json.dumps(
            summary.__dict__,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()