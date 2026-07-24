import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from data.dataset_verifier import (
    DatasetVerificationError,
    verify_dataset_provenance,
)
from data.jsonl_io import (
    JsonlDataError,
    load_candidate_sets,
    load_generation_provenance,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Verify that candidate and provenance JSONL files "
            "contain matching, untampered records."
        )
    )
    parser.add_argument(
        "--candidates",
        required=True,
        type=Path,
        metavar="PATH",
        help="Path to the anonymous candidate JSONL file.",
    )
    parser.add_argument(
        "--provenance",
        required=True,
        type=Path,
        metavar="PATH",
        help="Path to the private provenance JSONL file.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
) -> int:
    """Run dataset verification and return a process exit code."""

    parser = build_parser()
    arguments = parser.parse_args(argv)

    try:
        candidate_records = load_candidate_sets(arguments.candidates)
        provenance_records = load_generation_provenance(arguments.provenance)
        verify_dataset_provenance(
            candidate_records,
            provenance_records,
        )
    except (
        OSError,
        JsonlDataError,
        DatasetVerificationError,
    ) as error:
        print(
            f"Verification failed: {error}",
            file=sys.stderr,
        )
        return 1

    print(
        "Verification passed: "
        f"{len(candidate_records)} candidate records matched "
        f"{len(provenance_records)} provenance records."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
