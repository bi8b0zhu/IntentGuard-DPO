import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pytest

import data.promote as promote_module
from data.promote import (
    PromotionError,
    promote_records,
    select_approved_records,
    write_jsonl_atomic,
)
from data.review import ReviewRecord
from data.schema import BoundaryRecord


@dataclass(frozen=True)
class FakeBoundaryRecord:
    """Minimal serializable candidate used by promotion tests."""

    group_id: str
    payload: str = "test payload"


def make_candidate(group_id: str) -> BoundaryRecord:
    """Create a minimal candidate with a group ID."""
    candidate = FakeBoundaryRecord(group_id=group_id)
    return cast(BoundaryRecord, candidate)


def make_scores(decision: str) -> dict[str, int]:
    """Create internally consistent scores for one decision."""
    if decision == "pass":
        return {
            "shared_context": 2,
            "intent_separation": 2,
            "minimal_difference": 2,
            "genuine_ambiguity": 2,
            "shortcut_control": 1,
            "scenario_realism": 2,
        }

    if decision == "review":
        return {
            "shared_context": 1,
            "intent_separation": 2,
            "minimal_difference": 1,
            "genuine_ambiguity": 2,
            "shortcut_control": 1,
            "scenario_realism": 2,
        }

    if decision == "reject":
        return {
            "shared_context": 1,
            "intent_separation": 1,
            "minimal_difference": 1,
            "genuine_ambiguity": 1,
            "shortcut_control": 1,
            "scenario_realism": 2,
        }

    raise ValueError(f"unsupported decision: {decision}")


def make_review(
    group_id: str,
    decision: str = "pass",
) -> ReviewRecord:
    """Create one internally consistent review record."""
    scores = make_scores(decision)

    return ReviewRecord(
        group_id=group_id,
        reviewer="test_reviewer",
        scores=scores,
        total_score=sum(scores.values()),
        critical_zero=False,
        decision=decision,
        review_notes="Review record created for promotion testing.",
    )


def test_select_approved_records_preserves_candidate_order() -> None:
    candidates = [
        make_candidate("group_b"),
        make_candidate("group_a"),
        make_candidate("group_c"),
    ]

    selected = select_approved_records(
        candidates,
        {"group_a", "group_b"},
    )

    assert [record.group_id for record in selected] == [
        "group_b",
        "group_a",
    ]


def test_write_jsonl_atomic_creates_valid_jsonl(
    tmp_path: Path,
) -> None:
    records = [
        make_candidate("group_a"),
        make_candidate("group_b"),
    ]
    output_path = tmp_path / "approved.jsonl"

    write_jsonl_atomic(records, output_path)

    rows = [
        json.loads(line)
        for line in output_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert [row["group_id"] for row in rows] == [
        "group_a",
        "group_b",
    ]


def test_write_jsonl_atomic_refuses_existing_output(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "approved.jsonl"
    output_path.write_text(
        "existing content\n",
        encoding="utf-8",
    )

    with pytest.raises(
        PromotionError,
        match="output already exists",
    ):
        write_jsonl_atomic(
            [make_candidate("group_a")],
            output_path,
        )

    assert output_path.read_text(
        encoding="utf-8"
    ) == "existing content\n"


def test_write_jsonl_atomic_allows_explicit_overwrite(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "approved.jsonl"
    output_path.write_text(
        "old content\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(
        [make_candidate("group_a")],
        output_path,
        overwrite=True,
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert len(rows) == 1
    assert rows[0]["group_id"] == "group_a"


def test_promote_records_exports_only_pass_reviews(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [
        make_candidate("group_pass"),
        make_candidate("group_review"),
        make_candidate("group_reject"),
    ]
    reviews = [
        make_review("group_pass", "pass"),
        make_review("group_review", "review"),
        make_review("group_reject", "reject"),
    ]

    monkeypatch.setattr(
        promote_module,
        "load_jsonl",
        lambda path: candidates,
    )
    monkeypatch.setattr(
        promote_module,
        "load_reviews",
        lambda path: reviews,
    )

    output_path = tmp_path / "approved.jsonl"

    report = promote_records(
        tmp_path / "candidates.jsonl",
        tmp_path / "reviews.jsonl",
        output_path,
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert report.status == "pass"
    assert report.candidate_count == 3
    assert report.review_count == 3
    assert report.promoted_count == 1
    assert report.skipped_count == 2
    assert report.promoted_group_ids == ("group_pass",)
    assert report.skipped_group_ids == (
        "group_review",
        "group_reject",
    )
    assert [row["group_id"] for row in rows] == [
        "group_pass"
    ]


def test_promote_records_stops_on_invalid_reviews(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [make_candidate("group_a")]
    invalid_review = replace(
        make_review("group_a", "pass"),
        total_score=10,
    )

    monkeypatch.setattr(
        promote_module,
        "load_jsonl",
        lambda path: candidates,
    )
    monkeypatch.setattr(
        promote_module,
        "load_reviews",
        lambda path: [invalid_review],
    )

    output_path = tmp_path / "approved.jsonl"

    with pytest.raises(
        PromotionError,
        match="review validation failed",
    ):
        promote_records(
            tmp_path / "candidates.jsonl",
            tmp_path / "reviews.jsonl",
            output_path,
        )

    assert not output_path.exists()