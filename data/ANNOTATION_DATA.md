# Annotation Data Safety

IntentGuard-DPO separates reproducible demonstration data from private
human-annotation data.

## Directory policy

| Path | Purpose | Git policy |
|---|---|---|
| `data/demo_annotations/` | Synthetic examples for testing and demonstration | Tracked |
| `data/private_annotations/` | Private response-order mappings | Ignored |
| `data/annotation_results/` | Real human annotation results | Ignored |
| `outputs/annotation_demo/` | Reproducible demonstration outputs | Ignored |
| `outputs/annotation_runs/` | Resolved outputs from real annotation runs | Ignored |

## Security rules

1. Never send private response-order mappings to annotators.
2. Never commit real annotation results or annotator information.
3. Store only synthetic examples under `data/demo_annotations/`.
4. Inspect `git status` before every commit.
5. Run the Git-ignore safety tests before publishing changes.

## Before committing

Run:

```text
python -m pytest tests/test_annotation_gitignore.py -q
git status --short