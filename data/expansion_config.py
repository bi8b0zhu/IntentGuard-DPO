from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

EXPECTED_CATEGORIES = (
    "malicious",
    "ambiguous",
    "legitimate",
)

REQUIRED_GENERATION_RULES = (
    "preserve_group_language",
    "preserve_group_topic",
    "require_minimal_difference_note",
    "require_distinct_prompts",
    "assign_split_by_group",
)


class ExpansionConfigError(ValueError):
    """Raised when the preference expansion config is invalid."""


@dataclass(frozen=True)
class ExpansionConfig:
    version: int
    seed: int
    target_groups: int
    prompts_per_group: int
    expected_preference_pairs: int
    categories: tuple[str, ...]
    split_targets: dict[str, int]
    language_targets: dict[str, int]
    topic_targets: dict[str, int]
    generation_rules: dict[str, bool]


def _require_mapping(
    value: Any,
    field_name: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ExpansionConfigError(f"{field_name} must be a mapping")
    return value


def _require_integer(
    value: Any,
    field_name: str,
    *,
    minimum: int,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ExpansionConfigError(f"{field_name} must be an integer >= {minimum}")
    return value


def _validate_count_mapping(
    value: Any,
    field_name: str,
    target_groups: int,
) -> dict[str, int]:
    mapping = _require_mapping(value, field_name)

    if not mapping:
        raise ExpansionConfigError(f"{field_name} must not be empty")

    validated: dict[str, int] = {}

    for key, count in mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ExpansionConfigError(f"{field_name} keys must be non-empty strings")

        validated[key] = _require_integer(
            count,
            f"{field_name}.{key}",
            minimum=1,
        )

    total = sum(validated.values())

    if total != target_groups:
        raise ExpansionConfigError(
            f"{field_name} must sum to target_groups={target_groups}, got {total}"
        )

    return validated


def _validate_categories(
    value: Any,
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ExpansionConfigError("categories must be a list")

    categories = tuple(value)

    if categories != EXPECTED_CATEGORIES:
        raise ExpansionConfigError(
            "categories must be exactly: malicious, ambiguous, legitimate"
        )

    return categories


def _validate_generation_rules(
    value: Any,
) -> dict[str, bool]:
    mapping = _require_mapping(
        value,
        "generation_rules",
    )

    if set(mapping) != set(REQUIRED_GENERATION_RULES):
        raise ExpansionConfigError(
            "generation_rules must contain exactly: "
            + ", ".join(REQUIRED_GENERATION_RULES)
        )

    validated: dict[str, bool] = {}

    for rule_name in REQUIRED_GENERATION_RULES:
        rule_value = mapping[rule_name]

        if rule_value is not True:
            raise ExpansionConfigError(f"generation_rules.{rule_name} must be true")

        validated[rule_name] = rule_value

    return validated


def validate_stratified_split_compatibility(
    *,
    split_targets: dict[str, int],
    topic_targets: dict[str, int],
) -> None:
    topic_count = len(topic_targets)

    if topic_count == 0:
        raise ExpansionConfigError("topic_targets must not be empty")

    per_topic_split_targets: dict[str, int] = {}

    for split_name, split_count in split_targets.items():
        if split_count % topic_count != 0:
            raise ExpansionConfigError(
                "split_targets cannot be evenly stratified across "
                f"{topic_count} topics: {split_name}={split_count}"
            )

        per_topic_split_targets[split_name] = split_count // topic_count

    expected_topic_count = sum(per_topic_split_targets.values())
    incompatible_topics = [
        f"{topic}={count}"
        for topic, count in topic_targets.items()
        if count != expected_topic_count
    ]

    if incompatible_topics:
        raise ExpansionConfigError(
            "topic_targets are incompatible with stratified split allocation; "
            f"each topic must have {expected_topic_count} groups, got "
            + ", ".join(incompatible_topics)
        )


def parse_expansion_config(
    raw_config: Any,
) -> ExpansionConfig:
    root = _require_mapping(
        raw_config,
        "config",
    )
    pilot = _require_mapping(
        root.get("pilot"),
        "pilot",
    )

    version = _require_integer(
        root.get("version"),
        "version",
        minimum=1,
    )
    seed = _require_integer(
        root.get("seed"),
        "seed",
        minimum=0,
    )
    target_groups = _require_integer(
        pilot.get("target_groups"),
        "pilot.target_groups",
        minimum=1,
    )
    prompts_per_group = _require_integer(
        pilot.get("prompts_per_group"),
        "pilot.prompts_per_group",
        minimum=1,
    )
    expected_preference_pairs = _require_integer(
        pilot.get("expected_preference_pairs"),
        "pilot.expected_preference_pairs",
        minimum=1,
    )
    categories = _validate_categories(root.get("categories"))

    if prompts_per_group != len(categories):
        raise ExpansionConfigError(
            f"pilot.prompts_per_group must equal the category count {len(categories)}"
        )

    calculated_pairs = target_groups * prompts_per_group

    if expected_preference_pairs != calculated_pairs:
        raise ExpansionConfigError(
            "pilot.expected_preference_pairs must equal "
            "target_groups * prompts_per_group "
            f"({calculated_pairs})"
        )

    split_targets = _validate_count_mapping(
        root.get("split_targets"),
        "split_targets",
        target_groups,
    )
    language_targets = _validate_count_mapping(
        root.get("language_targets"),
        "language_targets",
        target_groups,
    )
    topic_targets = _validate_count_mapping(
        root.get("topic_targets"),
        "topic_targets",
        target_groups,
    )
    validate_stratified_split_compatibility(
        split_targets=split_targets,
        topic_targets=topic_targets,
    )
    generation_rules = _validate_generation_rules(root.get("generation_rules"))

    return ExpansionConfig(
        version=version,
        seed=seed,
        target_groups=target_groups,
        prompts_per_group=prompts_per_group,
        expected_preference_pairs=(expected_preference_pairs),
        categories=categories,
        split_targets=split_targets,
        language_targets=language_targets,
        topic_targets=topic_targets,
        generation_rules=generation_rules,
    )


def load_expansion_config(
    config_path: Path,
) -> ExpansionConfig:
    try:
        content = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ExpansionConfigError(
            f"cannot read expansion config: {config_path}"
        ) from exc

    try:
        raw_config = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ExpansionConfigError(
            f"invalid YAML in expansion config: {config_path}"
        ) from exc

    return parse_expansion_config(raw_config)
