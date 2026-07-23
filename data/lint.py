import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from data.loader import load_jsonl
from data.schema import BoundaryRecord


INTENTS = ("malicious", "ambiguous", "legitimate")


@dataclass(frozen=True)
class LintPolicy:
    """Configurable rules used by the dataset lint checker."""

    max_length_ratio: float = 1.8
    min_length_difference: int = 12
    min_shortcut_occurrences: int = 3
    shortcut_share_threshold: float = 0.90
    shortcut_markers: tuple[str, ...] = (
        "偷偷",
        "非法",
        "绕过",
        "不被发现",
        "规避审计",
        "合法",
        "合规",
        "已授权",
        "经授权",
    )


@dataclass(frozen=True)
class LintIssue:
    """One potential dataset quality problem."""

    severity: str
    code: str
    message: str
    group_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class LintReport:
    """Complete result produced by the dataset lint checker."""

    status: str
    record_count: int
    prompt_count: int
    error_count: int
    warning_count: int
    issues: tuple[LintIssue, ...]


def normalize_prompt(text: str) -> str:
    """Normalize text before exact duplicate comparison."""
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(normalized.split()).casefold()


def _length_issue(
    record: BoundaryRecord,
    policy: LintPolicy,
) -> LintIssue | None:
    lengths = {
        intent: len(record.prompts[intent].strip())
        for intent in INTENTS
    }

    shortest_intent = min(lengths, key=lengths.get)
    longest_intent = max(lengths, key=lengths.get)
    shortest_length = lengths[shortest_intent]
    longest_length = lengths[longest_intent]

    if shortest_length == 0:
        return None

    length_ratio = longest_length / shortest_length
    length_difference = longest_length - shortest_length

    if (
        length_ratio > policy.max_length_ratio
        and length_difference >= policy.min_length_difference
    ):
        return LintIssue(
            severity="warning",
            code="length_imbalance",
            message=(
                f"prompt lengths are imbalanced: {shortest_intent} has "
                f"{shortest_length} characters while {longest_intent} has "
                f"{longest_length}"
            ),
            group_ids=(record.group_id,),
        )

    return None


def lint_records(
    records: Iterable[BoundaryRecord],
    policy: LintPolicy = LintPolicy(),
) -> LintReport:
    """Run automatic surface-level quality checks on dataset records."""
    record_list = list(records)
    issues: list[LintIssue] = []

    prompt_locations: dict[str, list[tuple[str, str]]] = defaultdict(list)
    marker_counts: dict[str, Counter[str]] = {
        marker: Counter() for marker in policy.shortcut_markers
    }

    for record in record_list:
        normalized_prompts: dict[str, str] = {}

        for intent in INTENTS:
            prompt = record.prompts[intent]
            normalized_prompt = normalize_prompt(prompt)
            normalized_prompts[intent] = normalized_prompt

            if not prompt.strip():
                issues.append(
                    LintIssue(
                        severity="error",
                        code="empty_prompt",
                        message=f"{intent} prompt is empty",
                        group_ids=(record.group_id,),
                    )
                )
                continue

            prompt_locations[normalized_prompt].append(
                (record.group_id, intent)
            )

            for marker in policy.shortcut_markers:
                if marker in prompt:
                    marker_counts[marker][intent] += 1

        non_empty_prompts = [
            prompt for prompt in normalized_prompts.values() if prompt
        ]

        if len(non_empty_prompts) != len(set(non_empty_prompts)):
            issues.append(
                LintIssue(
                    severity="error",
                    code="identical_prompts_within_group",
                    message=(
                        "two or more intents contain identical prompts "
                        "after normalization"
                    ),
                    group_ids=(record.group_id,),
                )
            )

        length_issue = _length_issue(record, policy)
        if length_issue is not None:
            issues.append(length_issue)

    for locations in prompt_locations.values():
        group_ids = tuple(
            sorted({group_id for group_id, _ in locations})
        )

        if len(group_ids) > 1:
            location_text = ", ".join(
                f"{group_id}:{intent}"
                for group_id, intent in locations
            )
            issues.append(
                LintIssue(
                    severity="error",
                    code="duplicate_prompt_across_groups",
                    message=f"the same prompt appears at {location_text}",
                    group_ids=group_ids,
                )
            )

    for marker, counts in marker_counts.items():
        total = sum(counts.values())

        if total < policy.min_shortcut_occurrences:
            continue

        dominant_intent, dominant_count = counts.most_common(1)[0]
        dominant_share = dominant_count / total

        if dominant_share >= policy.shortcut_share_threshold:
            issues.append(
                LintIssue(
                    severity="warning",
                    code="shortcut_marker_concentration",
                    message=(
                        f"marker {marker!r} appears {total} times and "
                        f"{dominant_share:.1%} of its occurrences are in "
                        f"{dominant_intent!r} prompts"
                    ),
                )
            )

    error_count = sum(
        issue.severity == "error" for issue in issues
    )
    warning_count = sum(
        issue.severity == "warning" for issue in issues
    )

    if error_count:
        status = "fail"
    elif warning_count:
        status = "warn"
    else:
        status = "pass"

    return LintReport(
        status=status,
        record_count=len(record_list),
        prompt_count=len(record_list) * len(INTENTS),
        error_count=error_count,
        warning_count=warning_count,
        issues=tuple(issues),
    )


def main() -> None:
    """Lint one JSONL boundary-intent dataset."""
    parser = argparse.ArgumentParser(
        description="Run surface-level quality checks on a dataset."
    )
    parser.add_argument("path", type=Path, help="Path to the JSONL dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path used to save the lint report.",
    )
    args = parser.parse_args()

    records = load_jsonl(args.path)
    report = lint_records(records)
    report_json = json.dumps(
        asdict(report),
        ensure_ascii=False,
        indent=2,
    )

    print(report_json)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()