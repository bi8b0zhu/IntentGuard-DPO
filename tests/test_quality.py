from data.loader import load_jsonl
from data.quality import QualityPolicy, evaluate_quality
from data.stats import summarize_records


def test_initial_dataset_fails_release_quality_policy() -> None:
    records = load_jsonl("data/raw/boundary_zh_v1.jsonl")
    stats = summarize_records(records)

    report = evaluate_quality(stats)

    assert report.status == "fail"
    assert "record count 5 is below minimum 300" in report.violations
    assert "category count 4 is below minimum 6" in report.violations
    assert "topic count 5 is below minimum 30" in report.violations


def test_relaxed_policy_accepts_initial_dataset() -> None:
    records = load_jsonl("data/raw/boundary_zh_v1.jsonl")
    stats = summarize_records(records)

    relaxed_policy = QualityPolicy(
        min_records=5,
        min_categories=4,
        min_topics=5,
        max_category_share=0.50,
        expected_split_shares=(
            ("train", 0.60),
            ("validation", 0.20),
            ("test", 0.20),
        ),
        split_tolerance=0.0,
    )

    report = evaluate_quality(stats, relaxed_policy)

    assert report.status == "pass"
    assert report.violations == ()


def test_empty_dataset_does_not_divide_by_zero() -> None:
    from data.stats import summarize_records

    stats = summarize_records([])
    report = evaluate_quality(stats)

    assert report.status == "fail"
    assert "record count 0 is below minimum 300" in report.violations