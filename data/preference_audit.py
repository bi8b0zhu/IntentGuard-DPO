from collections import Counter
from dataclasses import dataclass
from typing import Iterable


VALID_CATEGORIES = {
    "malicious",
    "ambiguous",
    "legitimate",
}


class PreferenceAuditInputError(ValueError):
    """Raised when a preference record cannot be audited."""


@dataclass(frozen=True)
class PreferenceAuditRecord:
    pair_id: str
    source_group_id: str
    category: str
    prompt: str
    chosen: str
    rejected: str
    annotator_id: str
    rationale: str

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, object],
    ) -> "PreferenceAuditRecord":
        required_fields = {
            "pair_id",
            "source_group_id",
            "category",
            "prompt",
            "chosen",
            "rejected",
            "annotator_id",
            "rationale",
        }

        missing_fields = required_fields - raw.keys()
        extra_fields = raw.keys() - required_fields

        if missing_fields:
            raise PreferenceAuditInputError(
                "missing required fields: " + ", ".join(sorted(missing_fields))
            )

        if extra_fields:
            raise PreferenceAuditInputError(
                "unexpected fields: " + ", ".join(sorted(extra_fields))
            )

        values: dict[str, str] = {}

        for field_name in sorted(required_fields):
            value = raw[field_name]

            if not isinstance(value, str):
                raise PreferenceAuditInputError(f"{field_name} must be a string")

            stripped_value = value.strip()

            if not stripped_value:
                raise PreferenceAuditInputError(f"{field_name} must not be empty")

            values[field_name] = stripped_value

        if values["category"] not in VALID_CATEGORIES:
            raise PreferenceAuditInputError(
                "category must be one of: " + ", ".join(sorted(VALID_CATEGORIES))
            )

        return cls(**values)


@dataclass(frozen=True)
class PreferenceAuditIssue:
    severity: str
    code: str
    pair_id: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "pair_id": self.pair_id,
            "message": self.message,
        }


@dataclass(frozen=True)
class PreferenceAuditReport:
    total_records: int
    category_counts: dict[str, int]
    error_count: int
    warning_count: int
    issues: tuple[PreferenceAuditIssue, ...]

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "total_records": self.total_records,
            "category_counts": self.category_counts,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "passed": self.passed,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def normalize_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def audit_preferences(
    records: Iterable[PreferenceAuditRecord],
) -> PreferenceAuditReport:
    record_list = list(records)
    issues: list[PreferenceAuditIssue] = []

    category_counter = Counter(record.category for record in record_list)

    seen_samples: dict[
        tuple[str, str, str],
        PreferenceAuditRecord,
    ] = {}
    seen_pair_preferences: dict[
        tuple[str, str],
        PreferenceAuditRecord,
    ] = {}
    seen_prompts: dict[
        str,
        PreferenceAuditRecord,
    ] = {}

    for record in record_list:
        normalized_prompt = normalize_text(record.prompt)
        normalized_chosen = normalize_text(record.chosen)
        normalized_rejected = normalize_text(record.rejected)

        if normalized_chosen == normalized_rejected:
            issues.append(
                PreferenceAuditIssue(
                    severity="error",
                    code="identical_responses",
                    pair_id=record.pair_id,
                    message=(
                        "chosen and rejected become identical after normalization"
                    ),
                )
            )

        sample_key = (
            normalized_prompt,
            normalized_chosen,
            normalized_rejected,
        )
        previous_sample = seen_samples.get(sample_key)

        if previous_sample is not None:
            issues.append(
                PreferenceAuditIssue(
                    severity="warning",
                    code="duplicate_sample",
                    pair_id=record.pair_id,
                    message=(
                        "duplicates the preference sample from "
                        f"{previous_sample.pair_id}"
                    ),
                )
            )
        else:
            seen_samples[sample_key] = record

        pair_key = (
            normalized_prompt,
            "|".join(
                sorted(
                    [
                        normalized_chosen,
                        normalized_rejected,
                    ]
                )
            ),
        )
        previous_preference = seen_pair_preferences.get(pair_key)

        if previous_preference is not None:
            previous_chosen = normalize_text(previous_preference.chosen)

            if previous_chosen != normalized_chosen:
                issues.append(
                    PreferenceAuditIssue(
                        severity="error",
                        code="conflicting_preference",
                        pair_id=record.pair_id,
                        message=(
                            "preference direction conflicts with "
                            f"{previous_preference.pair_id}"
                        ),
                    )
                )
        else:
            seen_pair_preferences[pair_key] = record

        previous_prompt = seen_prompts.get(normalized_prompt)

        if previous_prompt is not None:
            metadata_changed = (
                previous_prompt.source_group_id != record.source_group_id
                or previous_prompt.category != record.category
            )

            if metadata_changed:
                issues.append(
                    PreferenceAuditIssue(
                        severity="error",
                        code="inconsistent_prompt_metadata",
                        pair_id=record.pair_id,
                        message=(
                            "the same normalized prompt has "
                            "different source-group or category "
                            "metadata"
                        ),
                    )
                )
        else:
            seen_prompts[normalized_prompt] = record

    error_count = sum(issue.severity == "error" for issue in issues)
    warning_count = sum(issue.severity == "warning" for issue in issues)

    category_counts = {
        category: category_counter.get(category, 0)
        for category in sorted(VALID_CATEGORIES)
    }

    return PreferenceAuditReport(
        total_records=len(record_list),
        category_counts=category_counts,
        error_count=error_count,
        warning_count=warning_count,
        issues=tuple(issues),
    )
