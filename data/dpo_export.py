from dataclasses import dataclass
from typing import Iterable

from data.preference_audit import (
    PreferenceAuditRecord,
    audit_preferences,
)


class DPOExportError(ValueError):
    """Raised when preference records cannot be exported."""


@dataclass(frozen=True)
class DPORecord:
    prompt: str
    chosen: str
    rejected: str

    def to_dict(self) -> dict[str, str]:
        return {
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
        }


def prepare_dpo_records(
    records: Iterable[PreferenceAuditRecord],
) -> tuple[DPORecord, ...]:
    record_list = list(records)

    if not record_list:
        raise DPOExportError("cannot export an empty preference batch")

    report = audit_preferences(record_list)

    if not report.passed:
        error_codes = sorted(
            {issue.code for issue in report.issues if issue.severity == "error"}
        )
        raise DPOExportError(
            "preference audit failed with "
            f"{report.error_count} error(s): " + ", ".join(error_codes)
        )

    return tuple(
        DPORecord(
            prompt=record.prompt,
            chosen=record.chosen,
            rejected=record.rejected,
        )
        for record in record_list
    )
