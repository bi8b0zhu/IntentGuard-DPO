from pathlib import Path

import pytest

from data.expansion_config import (
    ExpansionConfig,
    ExpansionConfigError,
)
from scripts import validate_expansion_config


def _make_config() -> ExpansionConfig:
    return ExpansionConfig(
        version=1,
        seed=20260724,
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


def test_parser_uses_default_config_path() -> None:
    parser = validate_expansion_config.build_parser()

    args = parser.parse_args([])

    assert args.config == validate_expansion_config.DEFAULT_CONFIG_PATH


def test_main_returns_zero_for_valid_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requested_paths: list[Path] = []

    def fake_load_config(
        config_path: Path,
    ) -> ExpansionConfig:
        requested_paths.append(config_path)
        return _make_config()

    monkeypatch.setattr(
        validate_expansion_config,
        "load_expansion_config",
        fake_load_config,
    )

    exit_code = validate_expansion_config.main(["--config", "configs/custom.yaml"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert requested_paths == [Path("configs/custom.yaml")]
    assert "Expansion config valid" in captured.out
    assert "target_groups: 50" in captured.out
    assert "expected_preference_pairs: 150" in captured.out
    assert captured.err == ""


def test_main_prints_complete_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        validate_expansion_config,
        "load_expansion_config",
        lambda config_path: _make_config(),
    )

    exit_code = validate_expansion_config.main([])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "version: 1" in captured.out
    assert "seed: 20260724" in captured.out
    assert "prompts_per_group: 3" in captured.out
    assert "categories: malicious, ambiguous, legitimate" in captured.out
    assert "split_targets: train=30, validation=10, test=10" in captured.out
    assert "language_targets: en=30, zh=20" in captured.out


def test_main_returns_two_for_invalid_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_load_config(
        config_path: Path,
    ) -> ExpansionConfig:
        raise ExpansionConfigError(f"cannot read expansion config: {config_path}")

    monkeypatch.setattr(
        validate_expansion_config,
        "load_expansion_config",
        fake_load_config,
    )

    exit_code = validate_expansion_config.main(["--config", "configs/missing.yaml"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert (
        "Expansion config invalid: "
        "cannot read expansion config: "
        "configs\\missing.yaml" in captured.err
    )
