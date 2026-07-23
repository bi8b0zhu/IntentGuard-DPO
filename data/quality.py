import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from data.loader import load_jsonl
from data.stats import DatasetStats, summarize_records


@dataclass(frozen=True)
class QualityPolicy:
    """Configurable quality requirements for a dataset release."""

    min_records: int = 300
    min_categories: int = 6
    min_topics: int = 30
    max_category_share: float = 0.35
    expected_split_shares: tuple[tuple[str, float], ...] = (
        ("train", 0.80),
        ("validation", 0.10),
        ("test", 0.10),
    )
    split_tolerance: float = 0.05


@dataclass(frozen=True)
class QualityReport:
    """Result of evaluating dataset statistics against a quality policy."""

    status: str
    stats: DatasetStats
    violations: tuple[str, ...]


def evaluate_quality(
    stats: DatasetStats,
    policy: QualityPolicy = QualityPolicy(),
) -> QualityReport:
    """Evaluate whether dataset statistics satisfy the quality policy."""
    violations: list[str] = []

    if stats.record_count < policy.min_records:
        violations.append(
            f"record count {stats.record_count} is below minimum "
            f"{policy.min_records}"
        )

    category_count = len(stats.records_by_category)
    if category_count < policy.min_categories:
        violations.append(
            f"category count {category_count} is below minimum "
            f"{policy.min_categories}"
        )

    topic_count = len(stats.records_by_topic)
    if topic_count < policy.min_topics:
        violations.append(
            f"topic count {topic_count} is below minimum {policy.min_topics}"
        )

    if stats.record_count > 0:
        for category, count in stats.records_by_category.items():
            share = count / stats.record_count
            if share > policy.max_category_share:
                violations.append(
                    f"category {category!r} share {share:.1%} exceeds maximum "
                    f"{policy.max_category_share:.1%}"
                )

        for split, expected_share in policy.expected_split_shares:
            actual_count = stats.records_by_split.get(split, 0)
            actual_share = actual_count / stats.record_count

            if abs(actual_share - expected_share) > policy.split_tolerance:
                violations.append(
                    f"split {split!r} share {actual_share:.1%} is outside "
                    f"expected {expected_share:.1%} ± "
                    f"{policy.split_tolerance:.1%}"
                )

    status = "pass" if not violations else "fail"

    return QualityReport(
        status=status,
        stats=stats,
        violations=tuple(violations),
    )


def main() -> None:
    """Evaluate the quality of a JSONL dataset."""
    parser = argparse.ArgumentParser(
        description="Evaluate dataset statistics against quality requirements."
    )
    parser.add_argument("path", type=Path, help="Path to the JSONL dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path used to save the quality report.",
    )
    args = parser.parse_args()

    records = load_jsonl(args.path)
    stats = summarize_records(records)
    report = evaluate_quality(stats)

    report_json = json.dumps(asdict(report), ensure_ascii=False, indent=2)
    print(report_json)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()