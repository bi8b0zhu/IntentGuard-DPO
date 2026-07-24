import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in {
    None,
    "",
}:
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[1]),
    )

from data.expansion_config import (
    ExpansionConfigError,
    load_expansion_config,
)
from data.expansion_plan import (
    ExpansionTask,
    build_expansion_tasks,
)

DEFAULT_CONFIG_PATH = Path("configs/preference_expansion.yaml")
DEFAULT_OUTPUT_PATH = Path("data/generated/preference_expansion_tasks.jsonl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Generate the deterministic preference expansion task plan.")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(f"Path to the expansion configuration (default: {DEFAULT_CONFIG_PATH})."),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            f"Path for the generated JSONL task plan (default: {DEFAULT_OUTPUT_PATH})."
        ),
    )
    return parser


def write_expansion_tasks(
    tasks: tuple[ExpansionTask, ...],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    lines = [
        json.dumps(
            task.to_dict(),
            ensure_ascii=False,
        )
        for task in tasks
    ]

    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _format_counts(
    counts: Counter[str],
) -> str:
    return ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))


def print_plan_summary(
    tasks: tuple[ExpansionTask, ...],
    output_path: Path,
) -> None:
    topic_counts = Counter(task.topic for task in tasks)
    language_counts = Counter(task.language for task in tasks)
    split_counts = Counter(task.split for task in tasks)

    print("Expansion plan generated")
    print(f"output_path: {output_path}")
    print(f"task_count: {len(tasks)}")
    print("language_counts: " + _format_counts(language_counts))
    print("split_counts: " + _format_counts(split_counts))
    print("topic_counts: " + _format_counts(topic_counts))


def main(
    argv: list[str] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_expansion_config(args.config)
        tasks = build_expansion_tasks(config)

        if len(tasks) != config.target_groups:
            raise ValueError(
                "generated task count does not equal "
                f"target_groups={config.target_groups}"
            )

        write_expansion_tasks(
            tasks,
            args.output,
        )
    except (
        ExpansionConfigError,
        OSError,
        ValueError,
    ) as exc:
        print(
            f"Expansion plan generation failed: {exc}",
            file=sys.stderr,
        )
        return 2

    print_plan_summary(
        tasks,
        args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
