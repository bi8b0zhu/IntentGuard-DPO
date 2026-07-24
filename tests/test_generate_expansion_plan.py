import json
from collections import Counter
from pathlib import Path

import pytest

from data.expansion_config import load_expansion_config
from data.expansion_plan import (
    ExpansionTask,
    build_expansion_tasks,
)
from scripts import generate_expansion_plan

CONFIG_PATH = Path("configs/preference_expansion.yaml")


def _build_real_tasks() -> tuple[ExpansionTask, ...]:
    config = load_expansion_config(CONFIG_PATH)
    return build_expansion_tasks(config)


def test_parser_uses_default_paths() -> None:
    parser = generate_expansion_plan.build_parser()

    args = parser.parse_args([])

    assert args.config == generate_expansion_plan.DEFAULT_CONFIG_PATH
    assert args.output == generate_expansion_plan.DEFAULT_OUTPUT_PATH


def test_writes_exactly_fifty_valid_json_lines(
    tmp_path: Path,
) -> None:
    tasks = _build_real_tasks()
    output_path = tmp_path / "tasks.jsonl"

    generate_expansion_plan.write_expansion_tasks(
        tasks,
        output_path,
    )

    lines = output_path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]

    assert len(lines) == 50
    assert len(records) == 50

    for record in records:
        assert set(record) == {
            "group_id",
            "topic",
            "language",
            "split",
        }


def test_repeated_writes_are_identical(
    tmp_path: Path,
) -> None:
    tasks = _build_real_tasks()
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"

    generate_expansion_plan.write_expansion_tasks(
        tasks,
        first_path,
    )
    generate_expansion_plan.write_expansion_tasks(
        tasks,
        second_path,
    )

    assert first_path.read_bytes() == second_path.read_bytes()


def test_main_generates_plan_and_returns_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_path = tmp_path / "generated" / "expansion_tasks.jsonl"

    exit_code = generate_expansion_plan.main(
        [
            "--config",
            str(CONFIG_PATH),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert output_path.exists()
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 50
    assert "Expansion plan generated" in captured.out
    assert "task_count: 50" in captured.out
    assert "language_counts: en=30, zh=20" in captured.out
    assert "split_counts: test=10, train=30, validation=10" in captured.out
    assert captured.err == ""


def test_real_plan_preserves_stratified_split_constraints() -> None:
    tasks = _build_real_tasks()
    topics = {task.topic for task in tasks}

    assert len(tasks) == 50
    assert Counter(task.language for task in tasks) == {
        "en": 30,
        "zh": 20,
    }
    assert Counter(task.split for task in tasks) == {
        "train": 30,
        "validation": 10,
        "test": 10,
    }

    for split in ("train", "validation", "test"):
        assert {task.topic for task in tasks if task.split == split} == topics

    for topic in topics:
        assert Counter(task.split for task in tasks if task.topic == topic) == {
            "train": 3,
            "validation": 1,
            "test": 1,
        }


def test_main_returns_two_for_missing_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_config = tmp_path / "missing.yaml"
    output_path = tmp_path / "should_not_exist.jsonl"

    exit_code = generate_expansion_plan.main(
        [
            "--config",
            str(missing_config),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert not output_path.exists()
    assert captured.out == ""
    assert "Expansion plan generation failed:" in captured.err
    assert "missing.yaml" in captured.err
