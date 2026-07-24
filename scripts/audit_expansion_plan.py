import argparse
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_PLAN_PATH = Path("data/generated/preference_expansion_tasks.jsonl")
REQUIRED_FIELDS = {
    "group_id",
    "topic",
    "language",
    "split",
}


class ExpansionPlanAuditError(ValueError):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Audit the cross-distribution of an expansion task plan.")
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=DEFAULT_PLAN_PATH,
        help=(f"Path to the generated JSONL plan (default: {DEFAULT_PLAN_PATH})."),
    )
    return parser


def load_plan_records(
    plan_path: Path,
) -> tuple[dict[str, str], ...]:
    try:
        text = plan_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ExpansionPlanAuditError(
            f"cannot read expansion plan: {plan_path}"
        ) from exc

    records: list[dict[str, str]] = []

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            raw_record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ExpansionPlanAuditError(
                f"line {line_number} is invalid JSON"
            ) from exc

        if not isinstance(raw_record, dict):
            raise ExpansionPlanAuditError(
                f"line {line_number} must contain a JSON object"
            )

        if set(raw_record) != REQUIRED_FIELDS:
            raise ExpansionPlanAuditError(
                f"line {line_number} must contain exactly {sorted(REQUIRED_FIELDS)}"
            )

        for field_name in REQUIRED_FIELDS:
            value = raw_record[field_name]

            if not isinstance(value, str) or not value:
                raise ExpansionPlanAuditError(
                    f"line {line_number} field "
                    f"{field_name!r} must be a "
                    "non-empty string"
                )

        records.append(
            {field_name: raw_record[field_name] for field_name in REQUIRED_FIELDS}
        )

    if not records:
        raise ExpansionPlanAuditError("expansion plan contains no records")

    group_ids = [record["group_id"] for record in records]

    if len(group_ids) != len(set(group_ids)):
        raise ExpansionPlanAuditError(
            "expansion plan contains duplicate group_id values"
        )

    return tuple(records)


def _format_counts(
    counts: Counter[str],
) -> str:
    return ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))


def print_language_by_split(
    records: tuple[dict[str, str], ...],
) -> None:
    languages = sorted({record["language"] for record in records})
    splits = sorted({record["split"] for record in records})

    print("language_by_split:")

    for split in splits:
        counts = Counter(
            record["language"] for record in records if record["split"] == split
        )
        formatted = ", ".join(
            f"{language}={counts[language]}" for language in languages
        )
        print(f"  {split}: {formatted}")


def print_topic_by_split(
    records: tuple[dict[str, str], ...],
) -> None:
    topics = sorted({record["topic"] for record in records})
    splits = sorted({record["split"] for record in records})

    print("topic_coverage_by_split:")

    for split in splits:
        present_topics = {
            record["topic"] for record in records if record["split"] == split
        }
        missing_topics = [topic for topic in topics if topic not in present_topics]

        print(f"  {split}: covered={len(present_topics)}/{len(topics)}")

        if missing_topics:
            print("    missing: " + ", ".join(missing_topics))
        else:
            print("    missing: none")


def print_plan_audit(
    records: tuple[dict[str, str], ...],
    plan_path: Path,
) -> None:
    language_counts = Counter(record["language"] for record in records)
    split_counts = Counter(record["split"] for record in records)
    topic_counts = Counter(record["topic"] for record in records)

    print("Expansion plan audit complete")
    print(f"plan_path: {plan_path}")
    print(f"task_count: {len(records)}")
    print("language_counts: " + _format_counts(language_counts))
    print("split_counts: " + _format_counts(split_counts))
    print("topic_counts: " + _format_counts(topic_counts))

    print_language_by_split(records)
    print_topic_by_split(records)


def main(
    argv: list[str] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        records = load_plan_records(args.plan)
    except ExpansionPlanAuditError as exc:
        print(
            f"Expansion plan audit failed: {exc}",
            file=sys.stderr,
        )
        return 2

    print_plan_audit(records, args.plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
