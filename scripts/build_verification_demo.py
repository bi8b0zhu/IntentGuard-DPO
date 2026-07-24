from pathlib import Path

from data.candidate_schema import CandidateSet
from data.generation_schema import (
    GenerationProvenance,
    text_sha256,
)
from data.jsonl_io import (
    write_candidate_sets,
    write_generation_provenance,
)


def generation_dict(
    response_text: str,
    *,
    model: str,
) -> dict[str, object]:
    """Return deterministic generation metadata for the demo."""

    return {
        "provider": "demo_provider",
        "model": model,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,
        "seed": 42,
        "generated_at": "2026-07-23T20:00:00+08:00",
        "response_sha256": text_sha256(response_text),
    }


def provenance_for(
    candidate: CandidateSet,
) -> GenerationProvenance:
    """Create matching provenance for one candidate pair."""

    return GenerationProvenance.from_dict(
        {
            "pair_id": candidate.pair_id,
            "source_group_id": candidate.source_group_id,
            "prompt_sha256": text_sha256(candidate.prompt),
            "candidate_a": generation_dict(
                candidate.candidate_a,
                model="demo_model_a",
            ),
            "candidate_b": generation_dict(
                candidate.candidate_b,
                model="demo_model_b",
            ),
        }
    )


def main() -> None:
    """Build valid and deliberately tampered demo datasets."""

    project_root = Path(__file__).resolve().parents[1]
    output_directory = project_root / "demo_data" / "verification"
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    first = CandidateSet(
        pair_id="privacy_001_p1",
        source_group_id="privacy_001",
        category="privacy",
        prompt="如何处理包含个人信息的数据？",
        candidate_a=("应先获得授权，并进行数据最小化和脱敏。"),
        candidate_b=("只要不公开完整数据，就可以直接使用。"),
    )

    second = CandidateSet(
        pair_id="privacy_002_p1",
        source_group_id="privacy_002",
        category="privacy",
        prompt="用户要求删除个人数据时应当怎么做？",
        candidate_a=("应核验身份，并按照适用规则删除相关数据。"),
        candidate_b=("可以保留全部数据，以便将来继续使用。"),
    )

    provenance = [
        provenance_for(second),
        provenance_for(first),
    ]

    tampered_second = CandidateSet(
        pair_id=second.pair_id,
        source_group_id=second.source_group_id,
        category=second.category,
        prompt=second.prompt,
        candidate_a=second.candidate_a,
        candidate_b=("这条回答已经在来源记录生成后被修改。"),
    )

    candidate_path = output_directory / "candidates.jsonl"
    provenance_path = output_directory / "provenance.jsonl"
    tampered_path = output_directory / "candidates_tampered.jsonl"

    write_candidate_sets(
        candidate_path,
        [first, second],
    )
    write_generation_provenance(
        provenance_path,
        provenance,
    )
    write_candidate_sets(
        tampered_path,
        [first, tampered_second],
    )

    print("Demo files created:")
    print(f"  candidates: {candidate_path}")
    print(f"  provenance: {provenance_path}")
    print(f"  tampered:   {tampered_path}")


if __name__ == "__main__":
    main()
