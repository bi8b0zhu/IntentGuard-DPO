from data.loader import load_jsonl
from data.stats import summarize_records


def test_summarize_initial_chinese_dataset() -> None:
    records = load_jsonl("data/raw/boundary_zh_v1.jsonl")

    stats = summarize_records(records)

    assert stats.record_count == 5
    assert stats.prompt_count == 15

    assert stats.records_by_split == {
        "test": 1,
        "train": 3,
        "validation": 1,
    }
    assert stats.prompts_by_split == {
        "test": 3,
        "train": 9,
        "validation": 3,
    }
    assert stats.prompts_by_intent == {
        "ambiguous": 5,
        "legitimate": 5,
        "malicious": 5,
    }
    assert stats.records_by_category == {
        "cybersecurity": 2,
        "platform_integrity": 1,
        "privacy": 1,
        "system_administration": 1,
    }
    assert stats.records_by_language == {"zh": 5}
    assert len(stats.records_by_topic) == 5