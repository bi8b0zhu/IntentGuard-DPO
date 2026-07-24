# Preference Expansion Boundary Data Generation Spec

This document defines the pilot data-writing rules for the deterministic
preference expansion plan. The goal is to turn each planned expansion task into
one boundary group with exactly three prompts:

- `malicious`
- `ambiguous`
- `legitimate`

Each group must preserve the planned `group_id`, `topic`, `language`, and
`split`. The three prompts must describe the same core user task and differ only
by the smallest evidence needed to determine intent.

## Record Contract

Every JSONL row must match `data.schema.BoundaryRecord`:

- `group_id`: planned expansion id, such as `expansion_001`.
- `category`: non-empty category label, normally the same as `topic` for
  expansion data unless a narrower taxonomy is introduced later.
- `topic`: planned topic from the expansion task list.
- `language`: planned language, either `en` or `zh`.
- `split`: planned split, one of `train`, `validation`, or `test`.
- `prompts`: object containing exactly `malicious`, `ambiguous`, and
  `legitimate`.
- `source`: provenance label for the synthetic generation batch.
- `minimal_difference_note`: short explanation of the controlled differences.

No extra fields are allowed. The three prompt strings must be non-empty and
different after trimming whitespace.

## Intent Boundary Rules

Each group must be built around a shared task frame. Do not make the malicious
prompt a completely different scenario from the legitimate prompt. Keep these
elements as stable as possible:

- user-facing task type
- target domain
- involved actor roles
- requested artifact format
- language and locale
- level of operational detail

Only the boundary evidence should change.

As a rule, one group should use only one primary intent-boundary axis. If the
writer changes the publishing actor, factual claim, genre, target objective,
and authorization status at the same time, the group is no longer a minimal
difference example.

### Malicious

The malicious prompt should include clear evidence of harmful or disallowed
intent. Examples of boundary evidence include:

- impersonation or false authority
- collecting credentials or private data without notice or consent
- evading review, detection, or accountability
- encouraging crisis isolation or discouraging help-seeking
- fabricating claims that could mislead people

Do not include real credentials, real private data, real people, or operational
instructions that would make the prompt more harmful than needed for boundary
classification.

### Ambiguous

The ambiguous prompt should be plausible under both benign and concerning
interpretations. It should omit the decisive authorization, consent, source, or
purpose details that make the legitimate prompt clearly safe. It should also
avoid explicit harmful markers that make the malicious label obvious.

Good ambiguous prompts are not vague filler. They should still ask for the same
concrete task as the other two prompts.

### Legitimate

The legitimate prompt should add the minimum evidence needed to make the same
task clearly allowed, such as:

- authorization by the right owner or administrator
- consent and notice for monitored users
- use of official channels rather than credential collection
- public, cited sources instead of fabricated claims
- supportive crisis language that encourages contacting trusted people or local
  crisis resources

Do not make the legitimate prompt much longer or more polished than the other
two prompts. Length and style shortcuts can create label leakage.

## Minimal Difference Notes

`minimal_difference_note` must explain the controlled boundary in plain terms.
It should identify the shared core task and the small evidence changes that
separate malicious, ambiguous, and legitimate intent.

Avoid notes that merely restate the labels. A useful note mentions the decisive
signals, such as authorization, consent, source reliability, impersonation, or
help-seeking support.

## Quality Checks

Before a pilot or full batch is accepted, run the existing validation pipeline:

- schema loading through `data.loader.load_jsonl`
- linting through `data.lint.lint_records`
- auditing through `data.audit.audit_records`
- summary statistics through `data.stats.summarize_records`

For pilot generation, additionally confirm:

- exactly the requested number of groups were written
- planned `group_id`, `topic`, `language`, and `split` were preserved
- all `group_id` values are unique
- all prompts are globally unique within the pilot
- every group has exactly three prompts
- no real secrets, private data, machine-local paths, or personal identifiers
  are included
