\# IntentGuard-DPO



A reproducible safety-alignment project for improving an LLM's ability to

distinguish malicious requests from ambiguous or legitimate boundary requests.



\## Core objectives



1\. Build an intent-contrast safety boundary dataset.

2\. Establish SFT and standard DPO baselines.

3\. Detect both harmful responses and over-refusal errors.

4\. Implement a dual-feedback data optimization loop.

5\. Explore risk-error-uncertainty weighted DPO.

6\. Evaluate each component through controlled ablation studies.



\## Planned pipeline



Data and evaluation baseline  

→ QLoRA-SFT  

→ Standard DPO  

→ Intent-contrast boundary data  

→ Dual-feedback loop  

→ Weighted DPO  

→ Ablation studies and demo



\## Repository structure



\- `data/`: data construction and validation

\- `trainers/`: SFT and DPO training

\- `alignment/`: project-specific alignment methods

\- `evaluation/`: safety, over-refusal and utility evaluation

\- `configs/`: experiment configurations

\- `tests/`: automated tests

\- `docs/`: methodology and experiment documentation

\- `results/`: generated experiment results

