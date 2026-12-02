# RSR-Edit

This repository is the paper-aligned implementation of **RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement**. Accepted by **AAAI 2027 (CCF-A).**

## Paper-to-code map

| Paper component | Implementation |
|---|---|
| Section 4.1: Early-stage MLP-key drift | `rsr_edit/exp1_mlp_drift.py` |
| Section 4.2: Middle-stage propagation drift | `rsr_edit/exp2_middle_relation_propagation.py` |
| Section 4.3: Late-stage old-answer extraction | `rsr_edit/exp3_late_answer_extract.py` |
| Section 4.4: Joint and cross-stage interventions | `rsr_edit/stagewise_causal_coupling_experiment.py` |
| Section 5: Three-stage refinement and controlled baselines | `rsr_edit/rsr_edit.py` |
| Shared rollback-case and base-edit utilities | `rsr_edit/rollback_common.py` |

`rsr_edit.py` implements the complete RSR-Edit method and the controlled Direct-RM, Uniform-HS, Random-Loc, no-projection, and stage-objective ablations. Every variant starts from the same base-edited model and uses the same editable parameter scope, Rep localization prompt, optimizer budget, and evaluation pipeline. The base editors under `baselines/` produce the base-edited parameters \(\theta_e\) and editable scope \(S_e\).

## Directory overview

- `rsr_edit/`: RSR-Edit and the four paper-facing mechanistic analyses.
- `baselines/`: ROME, MEMIT, PMET, r-ROME, and AlphaEdit implementations used as base editors.
- `hparams/`: editor hyperparameters for the supported model backbones.
- `exp_datas/`: CF-a and ZsRE-a Wiki/Rep/Que prompt files.
- `complete_results/`: default output root.
- `name_dict.py`: model, dataset, and base-editor registries.

## Required local paths

1. Replace each `xxx` in `name_dict.py` with the corresponding local model directory.
2. Replace any remaining `xxx` in the relevant hyperparameter or baseline configuration with the path described by its inline comment.
3. For the mechanistic scripts, set `ROLLBACK_CASES_ROOT` (or pass `--rollback_cases_root`) to a directory containing `filtered_rows.json` for the selected dataset and prefix type.

No machine-specific absolute path is included in the delivered project.

## Entry points

```bash
bash rsr_edit/run_rsr_edit.sh
bash rsr_edit/run_exp1.sh
bash rsr_edit/run_exp2.sh
bash rsr_edit/run_exp3.sh
bash rsr_edit/run_stagewise_causal_coupling.sh
```

The runner scripts use environment variables for common settings. By default, `run_rsr_edit.sh` runs Direct-RM, Uniform-HS, Random-Loc, RSR without ordered projection, and full RSR-Edit, then prints and saves per-seed and aggregate comparisons. See the comments at the top of each script.

## Environment

Install dependencies from `requirements.txt`, then configure the local paths above. Model-scale runs require the corresponding model weights, datasets/caches, and sufficient GPU memory.
