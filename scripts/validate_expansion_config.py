import argparse
import sys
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
    ExpansionConfig,
    ExpansionConfigError,
    load_expansion_config,
)

DEFAULT_CONFIG_PATH = Path("configs/preference_expansion.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Validate the preference expansion configuration.")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path to the expansion YAML configuration "
            f"(default: {DEFAULT_CONFIG_PATH})."
        ),
    )
    return parser


def _format_counts(
    counts: dict[str, int],
) -> str:
    return ", ".join(f"{name}={count}" for name, count in counts.items())


def print_config_summary(
    config: ExpansionConfig,
    config_path: Path,
) -> None:
    print("Expansion config valid")
    print(f"config_path: {config_path}")
    print(f"version: {config.version}")
    print(f"seed: {config.seed}")
    print(f"target_groups: {config.target_groups}")
    print(f"prompts_per_group: {config.prompts_per_group}")
    print(f"expected_preference_pairs: {config.expected_preference_pairs}")
    print("categories: " + ", ".join(config.categories))
    print("split_targets: " + _format_counts(config.split_targets))
    print("language_targets: " + _format_counts(config.language_targets))
    print("topic_targets: " + _format_counts(config.topic_targets))


def main(
    argv: list[str] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_expansion_config(args.config)
    except ExpansionConfigError as exc:
        print(
            f"Expansion config invalid: {exc}",
            file=sys.stderr,
        )
        return 2

    print_config_summary(
        config,
        args.config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
