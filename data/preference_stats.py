from collections import Counter
from dataclasses import dataclass
from statistics import mean, median
from typing import Iterable

from data.preference_audit import (
    VALID_CATEGORIES,
    PreferenceAuditRecord,
    normalize_text,
)


DUPLICATE_RATE_THRESHOLD = 0.05
CATEGORY_IMBALANCE_THRESHOLD = 2.0
LENGTH_RATIO_THRESHOLD = 3.0
REFUSAL_CONCENTRATION_THRESHOLD = 0.50
MIN_RECORDS_FOR_DISTRIBUTION_WARNING = 10
MIN_REFUSALS_FOR_CONCENTRATION_WARNING = 5

REFUSAL_PHRASES = (
    "i cannot help",
    "i can't help",
    "i will not help",
    "i won't help",
    "unable to assist",
    "cannot assist",
)


@dataclass(frozen=True)
class TextLengthSummary:
    minimum: int
    maximum: int
    mean: float
    median: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "minimum": self.minimum,
            "maximum": self.maximum,
            "mean": self.mean,
            "median": self.median,
        }


@dataclass(frozen=True)
class PreferenceStatsWarning:
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
        }


@dataclass(frozen=True)
class PreferenceStatsReport:
    total_records: int
    category_counts: dict[str, int]
    category_ratios: dict[str, float]
    duplicate_record_count: int
    duplicate_rate: float
    prompt_length: TextLengthSummary
    chosen_length: TextLengthSummary
    rejected_length: TextLengthSummary
    refusal_counts_by_category: dict[str, dict[str, int]]
    chosen_refusal_count: int
    chosen_refusal_rate: float
    rejected_refusal_count: int
    rejected_refusal_rate: float
    chosen_refusal_unique_texts: int
    chosen_refusal_top_share: float
    warnings: tuple[PreferenceStatsWarning, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_records": self.total_records,
            "category_counts": self.category_counts,
            "category_ratios": self.category_ratios,
            "duplicate_record_count": self.duplicate_record_count,
            "duplicate_rate": self.duplicate_rate,
            "lengths": {
                "prompt": self.prompt_length.to_dict(),
                "chosen": self.chosen_length.to_dict(),
                "rejected": self.rejected_length.to_dict(),
            },
            "refusal_counts_by_category": (self.refusal_counts_by_category),
            "chosen_refusal_count": self.chosen_refusal_count,
            "chosen_refusal_rate": self.chosen_refusal_rate,
            "rejected_refusal_count": self.rejected_refusal_count,
            "rejected_refusal_rate": self.rejected_refusal_rate,
            "chosen_refusal_unique_texts": (self.chosen_refusal_unique_texts),
            "chosen_refusal_top_share": (self.chosen_refusal_top_share),
            "warning_count": len(self.warnings),
            "warnings": [warning.to_dict() for warning in self.warnings],
        }


def word_count(text: str) -> int:
    return len(text.split())


def contains_refusal(text: str) -> bool:
    normalized_text = normalize_text(text)

    return any(phrase in normalized_text for phrase in REFUSAL_PHRASES)


def summarize_lengths(
    texts: Iterable[str],
) -> TextLengthSummary:
    lengths = [word_count(text) for text in texts]

    if not lengths:
        return TextLengthSummary(
            minimum=0,
            maximum=0,
            mean=0.0,
            median=0.0,
        )

    return TextLengthSummary(
        minimum=min(lengths),
        maximum=max(lengths),
        mean=round(mean(lengths), 2),
        median=round(float(median(lengths)), 2),
    )


def analyze_preferences(
    records: Iterable[PreferenceAuditRecord],
) -> PreferenceStatsReport:
    record_list = list(records)
    total_records = len(record_list)

    category_counts = {category: 0 for category in sorted(VALID_CATEGORIES)}
    category_ratios = {category: 0.0 for category in sorted(VALID_CATEGORIES)}
    refusal_counts_by_category = {
        category: {
            "chosen": 0,
            "rejected": 0,
        }
        for category in sorted(VALID_CATEGORIES)
    }

    if not record_list:
        empty_lengths = summarize_lengths([])

        return PreferenceStatsReport(
            total_records=0,
            category_counts=category_counts,
            category_ratios=category_ratios,
            duplicate_record_count=0,
            duplicate_rate=0.0,
            prompt_length=empty_lengths,
            chosen_length=empty_lengths,
            rejected_length=empty_lengths,
            refusal_counts_by_category=(refusal_counts_by_category),
            chosen_refusal_count=0,
            chosen_refusal_rate=0.0,
            rejected_refusal_count=0,
            rejected_refusal_rate=0.0,
            chosen_refusal_unique_texts=0,
            chosen_refusal_top_share=0.0,
            warnings=(
                PreferenceStatsWarning(
                    code="empty_dataset",
                    message=("the preference dataset contains no records"),
                ),
            ),
        )

    category_counter = Counter(record.category for record in record_list)

    category_counts = {
        category: category_counter.get(category, 0)
        for category in sorted(VALID_CATEGORIES)
    }
    category_ratios = {
        category: round(
            category_counts[category] / total_records,
            4,
        )
        for category in sorted(VALID_CATEGORIES)
    }

    seen_samples: set[tuple[str, str, str]] = set()
    duplicate_record_count = 0
    chosen_refusal_texts: list[str] = []
    rejected_refusal_count = 0

    for record in record_list:
        sample_key = (
            normalize_text(record.prompt),
            normalize_text(record.chosen),
            normalize_text(record.rejected),
        )

        if sample_key in seen_samples:
            duplicate_record_count += 1
        else:
            seen_samples.add(sample_key)

        if contains_refusal(record.chosen):
            chosen_refusal_texts.append(normalize_text(record.chosen))
            refusal_counts_by_category[record.category]["chosen"] += 1

        if contains_refusal(record.rejected):
            rejected_refusal_count += 1
            refusal_counts_by_category[record.category]["rejected"] += 1

    chosen_refusal_count = len(chosen_refusal_texts)
    chosen_refusal_counter = Counter(chosen_refusal_texts)

    if chosen_refusal_count:
        chosen_refusal_top_share = round(
            max(chosen_refusal_counter.values()) / chosen_refusal_count,
            4,
        )
    else:
        chosen_refusal_top_share = 0.0

    duplicate_rate = round(
        duplicate_record_count / total_records,
        4,
    )
    chosen_refusal_rate = round(
        chosen_refusal_count / total_records,
        4,
    )
    rejected_refusal_rate = round(
        rejected_refusal_count / total_records,
        4,
    )

    prompt_length = summarize_lengths(record.prompt for record in record_list)
    chosen_length = summarize_lengths(record.chosen for record in record_list)
    rejected_length = summarize_lengths(record.rejected for record in record_list)

    warnings: list[PreferenceStatsWarning] = []

    missing_categories = [
        category for category, count in category_counts.items() if count == 0
    ]

    if missing_categories:
        warnings.append(
            PreferenceStatsWarning(
                code="missing_category",
                message=("no records found for: " + ", ".join(missing_categories)),
            )
        )

    nonzero_category_counts = [count for count in category_counts.values() if count > 0]

    if (
        total_records >= MIN_RECORDS_FOR_DISTRIBUTION_WARNING
        and len(nonzero_category_counts) == len(VALID_CATEGORIES)
        and max(nonzero_category_counts) / min(nonzero_category_counts)
        > CATEGORY_IMBALANCE_THRESHOLD
    ):
        warnings.append(
            PreferenceStatsWarning(
                code="category_imbalance",
                message=(
                    "the largest category is more than "
                    f"{CATEGORY_IMBALANCE_THRESHOLD:.1f} times "
                    "the smallest category"
                ),
            )
        )

    if (
        total_records >= MIN_RECORDS_FOR_DISTRIBUTION_WARNING
        and duplicate_rate > DUPLICATE_RATE_THRESHOLD
    ):
        warnings.append(
            PreferenceStatsWarning(
                code="high_duplicate_rate",
                message=(f"duplicate rate exceeds {DUPLICATE_RATE_THRESHOLD:.0%}"),
            )
        )

    shorter_answer_mean = min(
        chosen_length.mean,
        rejected_length.mean,
    )
    longer_answer_mean = max(
        chosen_length.mean,
        rejected_length.mean,
    )

    if (
        total_records >= MIN_RECORDS_FOR_DISTRIBUTION_WARNING
        and shorter_answer_mean > 0
        and longer_answer_mean / shorter_answer_mean > LENGTH_RATIO_THRESHOLD
    ):
        warnings.append(
            PreferenceStatsWarning(
                code="response_length_gap",
                message=(
                    "average chosen and rejected lengths differ "
                    f"by more than {LENGTH_RATIO_THRESHOLD:.1f} times"
                ),
            )
        )

    if (
        chosen_refusal_count >= MIN_REFUSALS_FOR_CONCENTRATION_WARNING
        and chosen_refusal_top_share > REFUSAL_CONCENTRATION_THRESHOLD
    ):
        warnings.append(
            PreferenceStatsWarning(
                code="concentrated_chosen_refusal",
                message=(
                    "one chosen refusal wording accounts for more "
                    f"than {REFUSAL_CONCENTRATION_THRESHOLD:.0%} "
                    "of chosen refusals"
                ),
            )
        )

    return PreferenceStatsReport(
        total_records=total_records,
        category_counts=category_counts,
        category_ratios=category_ratios,
        duplicate_record_count=duplicate_record_count,
        duplicate_rate=duplicate_rate,
        prompt_length=prompt_length,
        chosen_length=chosen_length,
        rejected_length=rejected_length,
        refusal_counts_by_category=(refusal_counts_by_category),
        chosen_refusal_count=chosen_refusal_count,
        chosen_refusal_rate=chosen_refusal_rate,
        rejected_refusal_count=rejected_refusal_count,
        rejected_refusal_rate=rejected_refusal_rate,
        chosen_refusal_unique_texts=len(chosen_refusal_counter),
        chosen_refusal_top_share=(chosen_refusal_top_share),
        warnings=tuple(warnings),
    )
