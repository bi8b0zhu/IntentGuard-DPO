from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from data.expansion_config import (
    ExpansionConfigError,
    load_expansion_config,
    parse_expansion_config,
)

VALID_CONFIG = {
    "version": 1,
    "seed": 20260724,
    "pilot": {
        "target_groups": 50,
        "prompts_per_group": 3,
        "expected_preference_pairs": 150,
    },
    "categories": [
        "malicious",
        "ambiguous",
        "legitimate",
    ],
    "split_targets": {
        "train": 30,
        "validation": 10,
        "test": 10,
    },
    "language_targets": {
        "en": 30,
        "zh": 20,
    },
    "topic_targets": {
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
    "generation_rules": {
        "preserve_group_language": True,
        "preserve_group_topic": True,
        "require_minimal_difference_note": True,
        "require_distinct_prompts": True,
        "assign_split_by_group": True,
    },
}


def test_parse_valid_expansion_config() -> None:
    config = parse_expansion_config(deepcopy(VALID_CONFIG))

    assert config.version == 1
    assert config.seed == 20260724
    assert config.target_groups == 50
    assert config.prompts_per_group == 3
    assert config.expected_preference_pairs == 150
    assert config.categories == (
        "malicious",
        "ambiguous",
        "legitimate",
    )
    assert sum(config.split_targets.values()) == 50
    assert sum(config.language_targets.values()) == 50
    assert sum(config.topic_targets.values()) == 50


def test_load_expansion_config_from_yaml(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "expansion.yaml"
    config_path.write_text(
        yaml.safe_dump(
            VALID_CONFIG,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    config = load_expansion_config(config_path)

    assert config.target_groups == 50
    assert config.expected_preference_pairs == 150


def test_rejects_incorrect_preference_pair_count() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["pilot"]["expected_preference_pairs"] = 149

    with pytest.raises(
        ExpansionConfigError,
        match="target_groups \\* prompts_per_group",
    ):
        parse_expansion_config(raw_config)


def test_rejects_prompts_per_group_mismatch() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["pilot"]["prompts_per_group"] = 2
    raw_config["pilot"]["expected_preference_pairs"] = 100

    with pytest.raises(
        ExpansionConfigError,
        match="category count",
    ):
        parse_expansion_config(raw_config)


def test_rejects_incorrect_split_total() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["split_targets"]["train"] = 39

    with pytest.raises(
        ExpansionConfigError,
        match="split_targets must sum",
    ):
        parse_expansion_config(raw_config)


def test_rejects_incorrect_language_total() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["language_targets"]["zh"] = 19

    with pytest.raises(
        ExpansionConfigError,
        match="language_targets must sum",
    ):
        parse_expansion_config(raw_config)


def test_rejects_incorrect_topic_total() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["topic_targets"]["account_security"] = 4

    with pytest.raises(
        ExpansionConfigError,
        match="topic_targets must sum",
    ):
        parse_expansion_config(raw_config)


def test_rejects_split_targets_that_cannot_be_stratified_by_topic() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["split_targets"] = {
        "train": 31,
        "validation": 9,
        "test": 10,
    }

    with pytest.raises(
        ExpansionConfigError,
        match="cannot be evenly stratified",
    ):
        parse_expansion_config(raw_config)


def test_rejects_topic_targets_incompatible_with_stratified_splits() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["topic_targets"]["account_security"] = 4
    raw_config["topic_targets"]["privacy_and_tracking"] = 6

    with pytest.raises(
        ExpansionConfigError,
        match="each topic must have 5 groups",
    ):
        parse_expansion_config(raw_config)


def test_rejects_wrong_category_order() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["categories"] = [
        "legitimate",
        "ambiguous",
        "malicious",
    ]

    with pytest.raises(
        ExpansionConfigError,
        match="categories must be exactly",
    ):
        parse_expansion_config(raw_config)


def test_rejects_disabled_generation_rule() -> None:
    raw_config = deepcopy(VALID_CONFIG)
    raw_config["generation_rules"]["assign_split_by_group"] = False

    with pytest.raises(
        ExpansionConfigError,
        match=("generation_rules.assign_split_by_group must be true"),
    ):
        parse_expansion_config(raw_config)


def test_rejects_invalid_yaml(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        "pilot: [\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ExpansionConfigError,
        match="invalid YAML",
    ):
        load_expansion_config(config_path)


def test_rejects_missing_config_file(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "missing.yaml"

    with pytest.raises(
        ExpansionConfigError,
        match="cannot read expansion config",
    ):
        load_expansion_config(config_path)
