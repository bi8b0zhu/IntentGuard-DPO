import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from data.review import (
    ReviewLoadError,
    ReviewRecord,
    expected_decision,
    load_reviews,
    validate_reviews,
)
from data.schema import BoundaryRecord


def make_candidate(group_id: str) -> BoundaryRecord:
    """Create the minimal candidate object needed by validate_reviews."""
    candidate = SimpleNamespace(group_id=group_id)
    return cast(BoundaryRecord, candidate)


def make_review(
    group_id: str = "group_a",
    *,
    scores: dict[str, int] | None = None,
    total_score: int = 11,
    critical_zero: bool = False,
    decision: str = "pass",
) -> ReviewRecord:
    """Create one valid review record that tests may modify."""
    if scores is None:
        scores = {
            "shared_context": 2,
            "intent_separation": 2,
            "minimal_difference": 2,
            "genuine_ambiguity": 2,
            "shortcut_control": 1,
            "scenario_realism": 2,
        }

    return ReviewRecord(
        group_id=group_id,
        reviewer="test_reviewer",
        scores=scores,
        total_score=total_score,
        critical_zero=critical_zero,
        decision=decision,
        review_notes="A review record created for automated testing.",
    )


@pytest.mark.parametrize(
    ("total_score", "critical_zero", "decision"),
    [
        (12, False, "pass"),
        (10, False, "pass"),
        (9, False, "review"),
        (8, False, "review"),
        (7, False, "reject"),
        (12, True, "reject"),
    ],
)
def test_expected_decision(
    total_score: int,
    critical_zero: bool,
    decision: str,
) -> None:
    assert expected_decision(total_score, critical_zero) == decision


def test_validate_reviews_accepts_valid_reviews() -> None:
    candidates = [make_candidate("group_a")]
    reviews = [make_review("group_a")]

    report = validate_reviews(candidates, reviews)

    assert report.status == "pass"
    assert report.candidate_count == 1
    assert report.review_count == 1
    assert report.error_count == 0
    assert report.issues == ()


def test_validate_reviews_detects_wrong_total() -> None:
    candidates = [make_candidate("group_a")]
    reviews = [
        make_review(
            "group_a",
            total_score=10,
        )
    ]

    report = validate_reviews(candidates, reviews)
    issue_codes = {issue.code for issue in report.issues}

    assert report.status == "fail"
    assert "total_score_mismatch" in issue_codes


def test_validate_reviews_detects_critical_zero_errors() -> None:
    scores = {
        "shared_context": 2,
        "intent_separation": 0,
        "minimal_difference": 2,
        "genuine_ambiguity": 2,
        "shortcut_control": 1,
        "scenario_realism": 2,
    }
    candidates = [make_candidate("group_a")]
    reviews = [
        make_review(
            "group_a",
            scores=scores,
            total_score=9,
            critical_zero=False,
            decision="review",
        )
    ]

    report = validate_reviews(candidates, reviews)
    issue_codes = {issue.code for issue in report.issues}

    assert report.status == "fail"
    assert "critical_zero_mismatch" in issue_codes
    assert "decision_mismatch" in issue_codes


def test_validate_reviews_detects_missing_review() -> None:
    candidates = [
        make_candidate("group_a"),
        make_candidate("group_b"),
    ]
    reviews = [make_review("group_a")]

    report = validate_reviews(candidates, reviews)

    assert report.status == "fail"
    assert report.issues[0].code == "missing_review"
    assert report.issues[0].group_ids == ("group_b",)


def test_validate_reviews_detects_duplicate_review() -> None:
    candidates = [make_candidate("group_a")]
    reviews = [
        make_review("group_a"),
        make_review("group_a"),
    ]

    report = validate_reviews(candidates, reviews)

    assert report.status == "fail"
    assert report.issues[0].code == "duplicate_review"
    assert report.issues[0].group_ids == ("group_a",)


def test_validate_reviews_detects_unexpected_review() -> None:
    candidates = [make_candidate("group_a")]
    reviews = [
        make_review("group_a"),
        make_review("unknown_group"),
    ]

    report = validate_reviews(candidates, reviews)
    issue_codes = {issue.code for issue in report.issues}

    assert report.status == "fail"
    assert "unexpected_review" in issue_codes


def write_review(
    path: Path,
    review: ReviewRecord,
) -> None:
    path.write_text(
        json.dumps(asdict(review), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def test_load_reviews_rejects_out_of_range_score(
    tmp_path: Path,
) -> None:
    review = make_review()
    raw = asdict(review)
    raw["scores"]["shared_context"] = 3

    review_path = tmp_path / "invalid_score.jsonl"
    review_path.write_text(
        json.dumps(raw, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ReviewLoadError,
        match="score must be between 0 and 2",
    ):
        load_reviews(review_path)


def test_load_reviews_rejects_missing_dimension(
    tmp_path: Path,
) -> None:
    review = make_review()
    raw = asdict(review)
    del raw["scores"]["scenario_realism"]

    review_path = tmp_path / "missing_dimension.jsonl"
    review_path.write_text(
        json.dumps(raw, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ReviewLoadError,
        match="scores is missing dimensions",
    ):
        load_reviews(review_path)
