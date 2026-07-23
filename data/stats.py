import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from data.loader import load_jsonl
from data.schema import BoundaryRecord


@dataclass(frozen=True)
class DatasetStats:
    """Summary statistics for a boundary-intent dataset."""

    record_count: int
    prompt_count: int
    records_by_split: dict[str, int]
    prompts_by_split: dict[str, int]
    prompts_by_intent: dict[str, int]
    records_by_category: dict[str, int]
    records_by_topic: dict[str, int]
    records_by_language: dict[str, int]


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    """Convert a Counter into a consistently ordered dictionary."""
    return dict(sorted(counter.items()))


def summarize_records(records: Iterable[BoundaryRecord]) -> DatasetStats:
    """Calculate auditable distribution statistics for validated records."""
    record_list = list(records)

    records_by_split: Counter[str] = Counter()
    prompts_by_split: Counter[str] = Counter()
    prompts_by_intent: Counter[str] = Counter()
    records_by_category: Counter[str] = Counter()
    records_by_topic: Counter[str] = Counter()
    records_by_language: Counter[str] = Counter()

    for record in record_list:
        prompt_total = len(record.prompts)

        records_by_split[record.split] += 1
        prompts_by_split[record.split] += prompt_total
        records_by_category[record.category] += 1
        records_by_topic[record.topic] += 1
        records_by_language[record.language] += 1

        for intent_label in record.prompts:
            prompts_by_intent[intent_label] += 1

    return DatasetStats(
        record_count=len(record_list),
        prompt_count=sum(len(record.prompts) for record in record_list),
        records_by_split=_sorted_counts(records_by_split),
        prompts_by_split=_sorted_counts(prompts_by_split),
        prompts_by_intent=_sorted_counts(prompts_by_intent),
        records_by_category=_sorted_counts(records_by_category),
        records_by_topic=_sorted_counts(records_by_topic),
        records_by_language=_sorted_counts(records_by_language),
    )


def main() -> None:
    """Load a JSONL dataset and print its statistics as JSON."""
    parser = argparse.ArgumentParser(
        description="Generate statistics for a boundary-intent JSONL dataset."
    )
    parser.add_argument("path", type=Path, help="Path to the JSONL dataset.")
    args = parser.parse_args()

    records = load_jsonl(args.path)
    stats = summarize_records(records)

    print(json.dumps(asdict(stats), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()