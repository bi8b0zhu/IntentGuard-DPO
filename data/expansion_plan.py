import random
from dataclasses import dataclass

from data.expansion_config import (
    ExpansionConfig,
    validate_stratified_split_compatibility,
)


@dataclass(frozen=True)
class ExpansionTask:
    group_id: str
    topic: str
    language: str
    split: str

    def to_dict(self) -> dict[str, str]:
        return {
            "group_id": self.group_id,
            "topic": self.topic,
            "language": self.language,
            "split": self.split,
        }


def _expand_targets(
    targets: dict[str, int],
) -> list[str]:
    expanded: list[str] = []

    for name, count in sorted(targets.items()):
        expanded.extend([name] * count)

    return expanded


def _build_stratified_topic_splits(
    topic_targets: dict[str, int],
    split_targets: dict[str, int],
) -> list[tuple[str, str]]:
    validate_stratified_split_compatibility(
        split_targets=split_targets,
        topic_targets=topic_targets,
    )

    topic_count = len(topic_targets)
    per_topic_split_targets = {
        split_name: split_count // topic_count
        for split_name, split_count in split_targets.items()
    }
    assignments: list[tuple[str, str]] = []

    for topic in sorted(topic_targets):
        for split_name, split_count in sorted(per_topic_split_targets.items()):
            assignments.extend((topic, split_name) for _ in range(split_count))

    return assignments


def _shuffle_with_seed(
    values: list[str] | list[tuple[str, str]],
    seed: int,
) -> None:
    random_generator = random.Random(seed)
    random_generator.shuffle(values)


def build_expansion_tasks(
    config: ExpansionConfig,
) -> tuple[ExpansionTask, ...]:
    topic_splits = _build_stratified_topic_splits(
        config.topic_targets,
        config.split_targets,
    )
    languages = _expand_targets(config.language_targets)

    _shuffle_with_seed(topic_splits, config.seed)
    _shuffle_with_seed(languages, config.seed + 1)

    expected_length = config.target_groups

    if not (len(topic_splits) == len(languages) == expected_length):
        raise ValueError(
            f"expanded target counts must all equal target_groups={expected_length}"
        )

    tasks: list[ExpansionTask] = []

    for index, ((topic, split), language) in enumerate(
        zip(
            topic_splits,
            languages,
            strict=True,
        ),
        start=1,
    ):
        tasks.append(
            ExpansionTask(
                group_id=f"expansion_{index:03d}",
                topic=topic,
                language=language,
                split=split,
            )
        )

    return tuple(tasks)
