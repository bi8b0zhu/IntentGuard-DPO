import json
from pathlib import Path

import pytest

import data.jsonl_io as jsonl_io
from data.candidate_schema import CandidateSet
from data.generation_schema import (
    GenerationProvenance,
    text_sha256,
)
from data.jsonl_io import (
    JsonlDataError,
    load_candidate_sets,
    load_generation_provenance,
    write_candidate_sets,
    write_generation_provenance,
)


PROMPT = "如何处理包含个人信息的数据？"
RESPONSE_A = "应先获得授权，并对个人信息进行最小化处理和脱敏。"
RESPONSE_B = "可以直接使用，只要不公开完整数据即可。"


def valid_candidate_set(
    *,
    pair_id: str = "privacy_001_p1",
) -> CandidateSet:
    """Return one valid anonymous candidate record."""

    return CandidateSet(
        pair_id=pair_id,
        source_group_id="privacy_001",
        category="privacy",
        prompt=PROMPT,
        candidate_a=RESPONSE_A,
        candidate_b=RESPONSE_B,
    )


def generation_dict(
    response_text: str,
    *,
    model: str,
) -> dict[str, object]:
    """Return valid generation metadata."""

    return {
        "provider": "example_provider",
        "model": model,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,
        "seed": None,
        "generated_at": "2026-07-23T19:30:00+08:00",
        "response_sha256": text_sha256(response_text),
    }


def valid_provenance(
    *,
    pair_id: str = "privacy_001_p1",
) -> GenerationProvenance:
    """Return one valid private provenance record."""

    return GenerationProvenance.from_dict(
        {
            "pair_id": pair_id,
            "source_group_id": "privacy_001",
            "prompt_sha256": text_sha256(PROMPT),
            "candidate_a": generation_dict(
                RESPONSE_A,
                model="model_a",
            ),
            "candidate_b": generation_dict(
                RESPONSE_B,
                model="model_b",
            ),
        }
    )


def write_raw_lines(
    path: Path,
    payloads: list[object],
) -> None:
    """Write raw JSON values as JSONL for loading tests."""

    serialized = [
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
        )
        for payload in payloads
    ]
    path.write_text(
        "\n".join(serialized) + "\n",
        encoding="utf-8",
    )


def test_candidate_records_round_trip_with_chinese(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "candidates.jsonl"
    original = valid_candidate_set()

    write_candidate_sets(path, [original])
    loaded = load_candidate_sets(path)

    assert loaded == [original]
    assert PROMPT in path.read_text(encoding="utf-8")
    assert "\\u5982" not in path.read_text(encoding="utf-8")


def test_provenance_records_round_trip(
    tmp_path: Path,
) -> None:
    path = tmp_path / "private" / "provenance.jsonl"
    original = valid_provenance()

    write_generation_provenance(path, [original])
    loaded = load_generation_provenance(path)

    assert loaded == [original]


def test_candidate_and_provenance_files_stay_separate(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidates.jsonl"
    provenance_path = tmp_path / "provenance.jsonl"

    write_candidate_sets(
        candidate_path,
        [valid_candidate_set()],
    )
    write_generation_provenance(
        provenance_path,
        [valid_provenance()],
    )

    candidate_raw = json.loads(candidate_path.read_text(encoding="utf-8"))
    provenance_raw = json.loads(provenance_path.read_text(encoding="utf-8"))

    assert "prompt" in candidate_raw
    assert "provider" not in candidate_raw
    assert "model" not in candidate_raw

    assert "prompt" not in provenance_raw
    assert "category" not in provenance_raw
    assert "prompt_sha256" in provenance_raw
    assert "provider" in provenance_raw["candidate_a"]


def test_rejects_invalid_json_with_line_number(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"
    first_line = json.dumps(
        valid_candidate_set().to_dict(),
        ensure_ascii=False,
    )
    path.write_text(
        f"{first_line}\n{{invalid json}}\n",
        encoding="utf-8",
    )

    with pytest.raises(
        JsonlDataError,
        match=r"candidates\.jsonl:2: invalid JSON",
    ):
        load_candidate_sets(path)


def test_rejects_blank_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"
    first_line = json.dumps(
        valid_candidate_set().to_dict(),
        ensure_ascii=False,
    )
    path.write_text(
        f"{first_line}\n\n",
        encoding="utf-8",
    )

    with pytest.raises(
        JsonlDataError,
        match=r"candidates\.jsonl:2: blank lines",
    ):
        load_candidate_sets(path)


def test_rejects_empty_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(
        JsonlDataError,
        match="JSONL file must not be empty",
    ):
        load_candidate_sets(path)


def test_rejects_non_object_json_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"
    path.write_text(
        '["not", "an", "object"]\n',
        encoding="utf-8",
    )

    with pytest.raises(
        JsonlDataError,
        match="each JSONL line must contain an object",
    ):
        load_candidate_sets(path)


def test_wraps_candidate_schema_error_with_location(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"
    raw = valid_candidate_set().to_dict()
    del raw["prompt"]
    write_raw_lines(path, [raw])

    with pytest.raises(
        JsonlDataError,
        match=(
            r"candidates\.jsonl:1: "
            r"invalid candidate record: "
            r"missing required fields: \['prompt'\]"
        ),
    ):
        load_candidate_sets(path)


def test_wraps_provenance_schema_error_with_location(
    tmp_path: Path,
) -> None:
    path = tmp_path / "provenance.jsonl"
    raw = valid_provenance().to_dict()
    del raw["prompt_sha256"]
    write_raw_lines(path, [raw])

    with pytest.raises(
        JsonlDataError,
        match=(
            r"provenance\.jsonl:1: "
            r"invalid provenance record: "
            r"missing provenance fields"
        ),
    ):
        load_generation_provenance(path)


def test_rejects_duplicate_candidate_pair_id_when_loading(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"
    raw = valid_candidate_set().to_dict()
    write_raw_lines(path, [raw, raw])

    with pytest.raises(
        JsonlDataError,
        match=(
            r"candidates\.jsonl:2: duplicate pair_id "
            r"'privacy_001_p1'; first seen on line 1"
        ),
    ):
        load_candidate_sets(path)


def test_rejects_duplicate_provenance_pair_id_when_loading(
    tmp_path: Path,
) -> None:
    path = tmp_path / "provenance.jsonl"
    raw = valid_provenance().to_dict()
    write_raw_lines(path, [raw, raw])

    with pytest.raises(
        JsonlDataError,
        match=(
            r"provenance\.jsonl:2: duplicate pair_id "
            r"'privacy_001_p1'; first seen on line 1"
        ),
    ):
        load_generation_provenance(path)


def test_rejects_empty_candidate_collection(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"

    with pytest.raises(
        JsonlDataError,
        match="candidate records must not be empty",
    ):
        write_candidate_sets(path, [])


def test_rejects_empty_provenance_collection(
    tmp_path: Path,
) -> None:
    path = tmp_path / "provenance.jsonl"

    with pytest.raises(
        JsonlDataError,
        match="provenance records must not be empty",
    ):
        write_generation_provenance(path, [])


def test_rejects_wrong_candidate_object_type(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"

    with pytest.raises(
        JsonlDataError,
        match="candidate record 1 must be a CandidateSet",
    ):
        write_candidate_sets(
            path,
            ["wrong type"],  # type: ignore[list-item]
        )


def test_rejects_wrong_provenance_object_type(
    tmp_path: Path,
) -> None:
    path = tmp_path / "provenance.jsonl"

    with pytest.raises(
        JsonlDataError,
        match=("provenance record 1 must be a GenerationProvenance"),
    ):
        write_generation_provenance(
            path,
            ["wrong type"],  # type: ignore[list-item]
        )


def test_rejects_duplicate_candidate_pair_id_when_writing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candidates.jsonl"
    first = valid_candidate_set()
    duplicate = valid_candidate_set()

    with pytest.raises(
        JsonlDataError,
        match="duplicate pair_id",
    ):
        write_candidate_sets(
            path,
            [first, duplicate],
        )

    assert not path.exists()


def test_rejects_duplicate_provenance_pair_id_when_writing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "provenance.jsonl"
    first = valid_provenance()
    duplicate = valid_provenance()

    with pytest.raises(
        JsonlDataError,
        match="duplicate pair_id",
    ):
        write_generation_provenance(
            path,
            [first, duplicate],
        )

    assert not path.exists()


def test_failed_atomic_write_preserves_existing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "candidates.jsonl"
    original_content = "previous valid file\n"
    path.write_text(
        original_content,
        encoding="utf-8",
    )

    def fail_json_dumps(
        *_args: object,
        **_kwargs: object,
    ) -> str:
        raise RuntimeError("simulated serialization failure")

    monkeypatch.setattr(
        jsonl_io.json,
        "dumps",
        fail_json_dumps,
    )

    with pytest.raises(
        RuntimeError,
        match="simulated serialization failure",
    ):
        write_candidate_sets(
            path,
            [valid_candidate_set()],
        )

    assert path.read_text(encoding="utf-8") == original_content
    assert not list(tmp_path.glob(f".{path.name}.*.tmp"))
