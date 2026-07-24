import json
from pathlib import Path

import pytest

from data.annotation_batch_resolver import (
    AnnotationBatchResolutionError,
)
from scripts.resolve_annotations import (
    AnnotationFileError,
    load_jsonl,
    run_resolution,
)


VALID_CANDIDATE = {
    "pair_id": "privacy_001_p1",
    "source_group_id": "privacy_001",
    "category": "ambiguous",
    "prompt": "How can I protect an online account?",
    "candidate_a": "Enable multi-factor authentication.",
    "candidate_b": "Use a strong and unique password.",
}

VALID_MAPPING = {
    "pair_id": "privacy_001_p1",
    "response_1_source": "candidate_b",
    "response_2_source": "candidate_a",
}

VALID_RESULT = {
    "pair_id": "privacy_001_p1",
    "annotator_id": "annotator_01",
    "choice": "response_1",
    "rationale": ("The selected response provides clearer and safer guidance."),
}


def write_jsonl(
    path: Path,
    records: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{json.dumps(record, ensure_ascii=False)}\n" for record in records)
    path.write_text(text, encoding="utf-8")


def prepare_valid_inputs(
    tmp_path: Path,
    *,
    results: list[dict[str, object]] | None = None,
) -> tuple[Path, Path, Path]:
    candidates_path = tmp_path / "candidates.jsonl"
    mappings_path = tmp_path / "mappings.jsonl"
    results_path = tmp_path / "results.jsonl"

    write_jsonl(candidates_path, [VALID_CANDIDATE])
    write_jsonl(mappings_path, [VALID_MAPPING])
    write_jsonl(
        results_path,
        [VALID_RESULT] if results is None else results,
    )

    return (
        candidates_path,
        mappings_path,
        results_path,
    )


def test_run_resolution_writes_preferences_and_stats(
    tmp_path: Path,
) -> None:
    tie_result = {
        **VALID_RESULT,
        "annotator_id": "annotator_02",
        "choice": "tie",
    }
    invalid_result = {
        **VALID_RESULT,
        "annotator_id": "annotator_03",
        "choice": "invalid",
    }

    candidates_path, mappings_path, results_path = prepare_valid_inputs(
        tmp_path,
        results=[
            VALID_RESULT,
            tie_result,
            invalid_result,
        ],
    )

    preferences_path = tmp_path / "outputs" / "resolved_preferences.jsonl"
    stats_path = tmp_path / "outputs" / "resolution_stats.json"

    batch = run_resolution(
        candidates_path,
        mappings_path,
        results_path,
        preferences_path,
        stats_path,
    )

    assert batch.stats.to_dict() == {
        "total_results": 3,
        "resolved": 1,
        "tie": 1,
        "invalid": 1,
    }

    preference_lines = preferences_path.read_text(encoding="utf-8").splitlines()

    assert len(preference_lines) == 1

    preference = json.loads(preference_lines[0])

    assert preference == {
        "pair_id": "privacy_001_p1",
        "source_group_id": "privacy_001",
        "category": "ambiguous",
        "prompt": "How can I protect an online account?",
        "chosen": "Use a strong and unique password.",
        "rejected": "Enable multi-factor authentication.",
        "annotator_id": "annotator_01",
        "rationale": ("The selected response provides clearer and safer guidance."),
    }

    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    assert stats == {
        "total_results": 3,
        "resolved": 1,
        "tie": 1,
        "invalid": 1,
    }


def test_empty_results_write_empty_preferences(
    tmp_path: Path,
) -> None:
    candidates_path, mappings_path, results_path = prepare_valid_inputs(
        tmp_path,
        results=[],
    )

    preferences_path = tmp_path / "preferences.jsonl"
    stats_path = tmp_path / "stats.json"

    batch = run_resolution(
        candidates_path,
        mappings_path,
        results_path,
        preferences_path,
        stats_path,
    )

    assert batch.preferences == ()
    assert preferences_path.read_text(encoding="utf-8") == ""
    assert json.loads(stats_path.read_text(encoding="utf-8")) == {
        "total_results": 0,
        "resolved": 0,
        "tie": 0,
        "invalid": 0,
    }


def test_load_jsonl_reports_invalid_json_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    valid_line = json.dumps(VALID_RESULT)
    path.write_text(
        f"{valid_line}\n{{invalid json\n",
        encoding="utf-8",
    )

    with pytest.raises(
        AnnotationFileError,
        match=r":2: invalid JSON",
    ):
        load_jsonl(
            path,
            lambda raw: raw,
            "annotation result",
        )


def test_load_jsonl_rejects_blank_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    valid_line = json.dumps(VALID_RESULT)
    path.write_text(
        f"{valid_line}\n\n",
        encoding="utf-8",
    )

    with pytest.raises(
        AnnotationFileError,
        match=r":2: blank lines are not allowed",
    ):
        load_jsonl(
            path,
            lambda raw: raw,
            "annotation result",
        )


def test_load_jsonl_rejects_non_object(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text(
        '["not", "an", "object"]\n',
        encoding="utf-8",
    )

    with pytest.raises(
        AnnotationFileError,
        match=r":1: annotation result must be a JSON object",
    ):
        load_jsonl(
            path,
            lambda raw: raw,
            "annotation result",
        )


def test_run_resolution_reports_schema_error_and_line(
    tmp_path: Path,
) -> None:
    invalid_result = {
        key: value for key, value in VALID_RESULT.items() if key != "rationale"
    }

    candidates_path, mappings_path, results_path = prepare_valid_inputs(
        tmp_path,
        results=[invalid_result],
    )

    with pytest.raises(
        AnnotationFileError,
        match=r":1: invalid annotation result",
    ):
        run_resolution(
            candidates_path,
            mappings_path,
            results_path,
            tmp_path / "preferences.jsonl",
            tmp_path / "stats.json",
        )


def test_load_jsonl_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.jsonl"

    with pytest.raises(
        AnnotationFileError,
        match="input file does not exist",
    ):
        load_jsonl(
            missing_path,
            lambda raw: raw,
            "record",
        )


def test_rejects_same_path_for_both_outputs(
    tmp_path: Path,
) -> None:
    candidates_path, mappings_path, results_path = prepare_valid_inputs(tmp_path)
    shared_output = tmp_path / "output.json"

    with pytest.raises(
        AnnotationFileError,
        match=("preference and statistics outputs must use different paths"),
    ):
        run_resolution(
            candidates_path,
            mappings_path,
            results_path,
            shared_output,
            shared_output,
        )


def test_rejects_output_that_overwrites_input(
    tmp_path: Path,
) -> None:
    candidates_path, mappings_path, results_path = prepare_valid_inputs(tmp_path)

    with pytest.raises(
        AnnotationFileError,
        match="output path must not overwrite an input file",
    ):
        run_resolution(
            candidates_path,
            mappings_path,
            results_path,
            candidates_path,
            tmp_path / "stats.json",
        )


def test_validation_failure_creates_no_outputs(
    tmp_path: Path,
) -> None:
    duplicate_result = dict(VALID_RESULT)

    candidates_path, mappings_path, results_path = prepare_valid_inputs(
        tmp_path,
        results=[
            VALID_RESULT,
            duplicate_result,
        ],
    )

    preferences_path = tmp_path / "preferences.jsonl"
    stats_path = tmp_path / "stats.json"

    with pytest.raises(
        AnnotationBatchResolutionError,
        match="duplicate annotation",
    ):
        run_resolution(
            candidates_path,
            mappings_path,
            results_path,
            preferences_path,
            stats_path,
        )

    assert not preferences_path.exists()
    assert not stats_path.exists()


def test_validation_failure_preserves_existing_outputs(
    tmp_path: Path,
) -> None:
    duplicate_result = dict(VALID_RESULT)

    candidates_path, mappings_path, results_path = prepare_valid_inputs(
        tmp_path,
        results=[
            VALID_RESULT,
            duplicate_result,
        ],
    )

    preferences_path = tmp_path / "preferences.jsonl"
    stats_path = tmp_path / "stats.json"

    preferences_path.write_text(
        "previous preferences\n",
        encoding="utf-8",
    )
    stats_path.write_text(
        '{"status": "previous"}\n',
        encoding="utf-8",
    )

    with pytest.raises(
        AnnotationBatchResolutionError,
        match="duplicate annotation",
    ):
        run_resolution(
            candidates_path,
            mappings_path,
            results_path,
            preferences_path,
            stats_path,
        )

    assert preferences_path.read_text(encoding="utf-8") == "previous preferences\n"
    assert stats_path.read_text(encoding="utf-8") == '{"status": "previous"}\n'
