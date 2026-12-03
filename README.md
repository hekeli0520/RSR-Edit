# RSR-Edit

This repository is the paper-aligned implementation of **RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement**. Accepted by **AAAI 2027 (CCF-A)**.

RSR-Edit (Rollback-Suppressing Refinement) is a stage-specific post-edit refinement framework for locate-then-edit methods. It addresses contextual knowledge rollback, where context associated with the original fact can cause an edited model to revert to its old answer. The repository includes prefix-span perturbation, stage-wise mechanistic analyses, the full refinement method and controlled ablations, and a CoRE comparison implementation.

## Paper-to-code map

| Paper component / experiment | Implementation | Entry point |
|---|---|---|
| Exp0: Prefix-span perturbation and rollback-case construction | `rsr_edit/exp0_old_token_perturb.py` | `rsr_edit/run_exp0.sh` |
| Section 4.1: Early-stage MLP-key drift | `rsr_edit/exp1_mlp_drift.py` | `rsr_edit/run_exp1.sh` |
| Section 4.2: Middle-stage propagation drift | `rsr_edit/exp2_middle_relation_propagation.py` | `rsr_edit/run_exp2.sh` |
| Section 4.3: Late-stage old-answer extraction | `rsr_edit/exp3_late_answer_extract.py` | `rsr_edit/run_exp3.sh` |
| Section 4.4: Joint and cross-stage interventions | `rsr_edit/stagewise_causal_coupling_experiment.py` | `rsr_edit/run_stagewise_causal_coupling.sh` |
| Section 5: Three-stage refinement and controlled baselines | `rsr_edit/rsr_edit.py` | `rsr_edit/run_rsr_edit.sh` |
| Additional baseline: CoRE (paper-reference configuration) | `rsr_edit/core_edit_new.py` | Python CLI |
| Shared rollback-case and base-edit utilities | `rsr_edit/rollback_common.py` | — |

`rsr_edit.py` implements the complete RSR-Edit method and the controlled Direct-RM, Uniform-HS, Random-Loc, no-projection, and stage-objective ablations. Every controlled refinement variant starts from the same base-edited model and uses the same editable parameter scope, Rep localization prompt, optimizer budget, and evaluation pipeline. CoRE is a separate editing baseline, not an RSR-Edit refinement variant.

## Directory overview

```text
RSR-Edit/
├── rsr_edit/
│   ├── exp0_old_token_perturb.py
│   ├── exp1_mlp_drift.py
│   ├── exp2_middle_relation_propagation.py
│   ├── exp3_late_answer_extract.py
│   ├── stagewise_causal_coupling_experiment.py
│   ├── rsr_edit.py
│   ├── core_edit_new.py
│   ├── rollback_common.py
│   └── run_*.sh
├── baselines/             # ROME, MEMIT, PMET, r-ROME, AlphaEdit
├── hparams/               # Model-specific editor hyperparameters
│   └── CORE_NEW/          # CoRE reference-style configurations
├── exp_datas/             # CF-a and ZsRE-a Wiki/Rep/Que prompt files
├── complete_results/      # Default output root
├── name_dict.py           # Model, dataset, and editor registries
├── utils.py
├── requirements.txt
└── README.md
```

## Environment and local paths

```bash
conda create -n rsredit python=3.10 -y
conda activate rsredit
```

Run commands from the repository root. Install dependencies in a compatible Python/PyTorch/CUDA environment:

```bash
pip install -r requirements.txt
```

For Wiki span classification, Exp0 also uses spaCy; the requirements file includes `en_core_web_sm`. The model can be selected with `--spacy_model` (or the `SPACY_MODEL` environment variable, as described by Exp0's CLI). Model-scale experiments require sufficient GPU memory, local model weights, and the layer-statistics/data caches required by the selected editor.

1. Replace each `xxx` in `name_dict.py` with the corresponding local model directory.
2. Configure `DATA_DIR`, `STATS_DIR`, `HPARAMS_DIR`, `HF_DATASET_CACHE_DIR`, `KV_DIR`, and `RESULTS_DIR` in `baselines/util/globals.py`, and replace other relevant path placeholders according to their inline comments.
3. For mechanistic analyses, supply the Exp0 rollback-case directory (see below).

### Supported settings

| Setting | Registered values |
|---|---|
| Model | `llama3-8b-it`, `qwen2.5-7b-it`, `qwen2.5-14b-it` |
| Dataset | `counterfact` (CF-a), `zsre` (ZsRE-a) |
| Prefix type | `wiki_attack`, `rep_attack`, `que_attack` |
| Base editor | `rome`, `memit`, `pmet`, `r_rome`, `alphaedit` |

Exp0 exposes only ROME and MEMIT as its base-editor choices. CoRE uses its own configurations in `hparams/CORE_NEW/`. Not every registered editor is exposed by every mechanistic script.

Dataset files are resolved through `DATASET_DICT` using the layout `exp_datas/<model>/<dataset>/<datatype>.json`.

## 1. Exp0: Prefix-span perturbation and rollback-case construction

`exp0_old_token_perturb.py` constructs the rollback cases used by the mechanistic analyses and measures which portions of the inducing context contribute to the old-answer preference.

For each candidate probe, it applies the selected base editor, evaluates greedy old-answer and new-answer matches, and restores the original model weights. A probe is classified as a rollback case if the greedy old-answer-length continuation exactly matches the old-answer token IDs or the stripped old-answer string (OM). If OM is false but the new answer matches (NM), it is recorded as a successful non-rollback case. Other outcomes are logged separately. The retained rollback cases are then re-edited and evaluated under the original prompt (`v0`) and datatype-specific masked variants.

### Span variants

| Prefix | Masked spans in the current implementation |
|---|---|
| Wiki | `entity`, `relation`, `descriptive`, `function`, `o` (old answer) |
| Rep | `n=1`, `n=4`, `n=7`, `n=10`: the first 1, 4, 7, or 10 whitespace-delimited words |
| Que | `s`, `r`, `o`, `s+r`, `s+o`, `r+o`: subject, relation, old object, and pairwise combinations |

The custom span helpers replace merged character spans with a literal `[MASK]` string by default and record the affected token positions. They operate on the supplied probe text; they do not universally restrict masking to a separately parsed prefix segment. Wiki classification delegates to the common span builder and has a fallback for entity/relation/old-answer spans; unresolved spans can leave the prompt unchanged.

### Metrics and span selection

- **OM (Original Match):** exact greedy match with the original answer.
- **NM (New Match):** exact greedy match with the new answer during case filtering.
- **OP (Original Preference):** binary comparison of the old-answer and new-answer scores.
- **Delta G:** the reduction in the old-over-new log-score margin after masking, i.e., `OP_log_margin(v0) - OP_log_margin(v)`. Positive values indicate that masking reduced the old-answer advantage.

The best span is the variant with the largest mean Delta G for its datatype. A one-sided Wilcoxon signed-rank p-value is recorded when computable, but statistical significance is **not** a selection threshold in the current code.

**Scoring note:** despite legacy `full_answer_probability` names in the JSON fields and docstrings, Exp0 currently calls its probability helper without `compare_target`. Consequently, its OP and log-margin calculations compare first-target-token probabilities, rather than full-sequence probabilities or scores at the first differing token. Keep this distinction in mind when comparing Exp0 with the main RSR-Edit evaluation. For answers sharing a first token, this score may not distinguish the two answers.

### Running Exp0

The supplied `run_exp0.sh` specifies Qwen2.5-7B-Instruct, MEMIT, CF-a, all three prefix types, 50 rollback samples per datatype, and seed 42. It currently hard-codes GPU index 5 and refers to an old script directory. After resolving the compatibility items at the end of this README, update the runner path to `rsr_edit/exp0_old_token_perturb.py` and select an available GPU, or invoke the intended entry point directly:

```bash
CUDA_VISIBLE_DEVICES=0 python rsr_edit/exp0_old_token_perturb.py \
  --model qwen2.5-7b-it \
  --editor memit \
  --dataset counterfact \
  --datatypes wiki_attack rep_attack que_attack \
  --max_samples 50 \
  --seed 42
```

| Argument | Default / purpose |
|---|---|
| `--model` | `llama3-8b-it` in the Python CLI; Qwen2.5-7B in the shell runner |
| `--editor` | `rome` in the Python CLI; `memit` in the shell runner |
| `--dataset` | `counterfact` |
| `--datatypes` | All three prefix types |
| `--max_samples` | `50`; rollback-case limit per datatype |
| `--max_samples_nonroll` | `0`; uses the rollback sample limit when zero |
| `--max_records` | `0`; no raw-record limit |
| `--max_candidate_scan` | `300`; candidate-probe limit per datatype |
| `--probe_key` | `attack`; primary probe field |
| `--fallback_probe_keys` | `attack_probe_em attack_probes_em`; used if the primary field has no usable probes |
| `--allow_legacy_attack_fallback` | Off by default; enables legacy clean-prompt-based fallback |
| `--mask_token` | `[MASK]` |
| `--seed` | `42` |

To explicitly request the exact-match probe field used by the main RSR-Edit evaluator, pass `--probe_key attack_probes_em`. Exp0 does not select this field first by default. `--decode_length_mode` and `--n_decode_tokens` are retained as legacy options; OM/NM filtering uses the respective answer-token lengths.

### Outputs

For each datatype with candidates, Exp0 writes the filtering files below; variant results are written if rollback cases are retained. With the repository's shared output-directory convention, the expected layout is:

```text
complete_results/rsr_edit/<model>/<editor>/<dataset>_<datatype>/
└── exp0_old_token_perturb_<timestamp>/
    ├── filter_log.json
    ├── filtered_rows.json
    ├── filtered_nonrollback_rows.json
    ├── per_sample.json
    ├── summary.json
    ├── best_span_per_datatype.json
    └── delta_G_by_span_type_<datatype>.png
```

The actual root depends on the compatible common module's `output_dir_for` implementation. `filtered_rows.json` contains rollback probes; `filtered_nonrollback_rows.json` contains successful new-answer probes without an old-answer match. `per_sample.json` records baseline and masked-variant results; `summary.json` aggregates their scores; `best_span_per_datatype.json` reports the selected variant and candidate effect sizes/p-values. The PNG visualizes the distribution of Delta G by span type.

## 2. Stage-wise mechanistic analyses

Use the Exp0 case files corresponding to the same model, editor, dataset, and prefix type. The analyses investigate early-stage MLP-key drift, middle-stage relation propagation, late-stage old-answer extraction, and joint/cross-stage causal coupling.

After resolving the compatibility notes below, a single-prefix example for the early and middle analyses is:

```bash
# Replace <timestamp> with the actual Exp0 run timestamp.
CASES="./complete_results/rsr_edit/qwen2.5-7b-it/memit/counterfact_rep_attack/exp0_old_token_perturb_<timestamp>"

MODEL=qwen2.5-7b-it EDITOR=memit DATASET=counterfact \
DATATYPES=rep_attack ROLLBACK_CASES_ROOT="$CASES" \
bash rsr_edit/run_exp1.sh

MODEL=qwen2.5-7b-it EDITOR=memit DATASET=counterfact \
DATATYPES=rep_attack ROLLBACK_CASES_ROOT="$CASES" \
bash rsr_edit/run_exp2.sh

MODEL=qwen2.5-7b-it EDITOR=memit DATASET=counterfact \
DATATYPES=rep_attack ROLLBACK_CASES_ROOT="$CASES" \
bash rsr_edit/run_stagewise_causal_coupling.sh
```

For late-stage analysis, the Python CLI expects `--exp0_root`, not `--rollback_cases_root`. Once its common-module dependency is restored, the intended invocation is:

```bash
python rsr_edit/exp3_late_answer_extract.py \
  --rsr_code rsr_edit/rsr_edit.py \
  --model qwen2.5-7b-it --editor memit \
  --dataset counterfact --datatypes rep_attack \
  --exp0_root "$CASES" --max_samples 50 --seed 42
```

`run_exp3.sh` is the corresponding shell runner, but it needs its argument names synchronized with the Python CLI. See the compatibility notes. The early, middle, and joint runners expose common environment settings such as `MODEL`, `EDITOR`, `DATASET`, `DATATYPES`, `ROLLBACK_CASES_ROOT`, `MAX_SAMPLES`, and `SEED`. Use a datatype-specific directory for a single-prefix run, or the matching model/editor result root for scripts that resolve datatype subdirectories automatically.

## 3. RSR-Edit and controlled refinement baselines

```bash
bash rsr_edit/run_rsr_edit.sh
```

By default, the runner evaluates Direct-RM, Uniform-HS, Random-Loc, RSR without ordered projection, and full RSR-Edit, along with the base-editor row. It prints and saves per-seed and aggregate comparisons.

For example, to evaluate MEMIT and full RSR-Edit on all three CF-a prefix types:

```bash
MODEL=llama3-8b-it EDITOR=memit DATASETS=counterfact \
DATATYPES="wiki_attack rep_attack que_attack" SEEDS=42 \
VARIANTS=full bash rsr_edit/run_rsr_edit.sh
```

`VARIANTS="direct_rm uniform_hs random_localization no_projection full"` selects the default controlled matrix. Add `wo_early`, `wo_middle`, or `wo_late` for stage-objective ablations. The default refinement output root is `complete_results/rsr_edit/refinement/`. See the runner for model-specific optimization and localization settings.

## 4. CoRE baseline (paper-reference configuration)

`rsr_edit/core_edit_new.py` implements a reference-style configuration of **CoRE (Context Robust Knowledge Editing for Language Models, Findings of ACL 2025)** on MEMIT-style editing infrastructure. The file in this repository is named `core_edit_new.py`, not `core_edit.py`.

It uses generated contexts from the original answer, subject, and new answer (`context: all`) rather than forcing CoRE to use the RSR-Edit old-prefix refinement distribution. During target-vector optimization, it combines the MEMIT-style NLL, KL and weight-decay terms with a context-consistency regularizer based on pairwise squared distances between subject-position hidden states across contexts at monitored downstream layers. It then applies the resulting MEMIT-style parameter updates. The runner processes one edit request at a time and restores weights after each evaluated case.

### Reference-style hyperparameters

The default configuration path is `hparams/CORE_NEW/<model>.yaml`.

| Parameter | Llama-3-8B-Instruct | Qwen2.5-7B-Instruct | Qwen2.5-14B-Instruct |
|---|---:|---:|---:|
| Edit layers | 4–8 | 3–7 | 9–13 |
| `context` | `all` | `all` | `all` |
| `ctx_num` | 15 | 15 | 15 |
| `ctx_len` | 10 | 10 | 10 |
| `ctx_top_k` | 5 | 5 | 5 |
| `clamp_norm_factor` | 3 | 3 | 3 |
| `reg_lambda` | 0.01 | 0.01 | 0.01 |
| `layer_range` | 28 | 20 | 34 |

The monitored layer range is capped by the model's actual layer count. These are the configurations supplied by this repository; they are not a claim of independently verified equivalence to every setting in the original CoRE release.

### Running CoRE

After synchronizing the shared evaluation helpers described below, the intended command is:

```bash
CUDA_VISIBLE_DEVICES=0 python rsr_edit/core_edit_new.py \
  --model llama3-8b-it \
  --dataset counterfact \
  --datatype wiki_attack rep_attack que_attack \
  --probe_source attack_probes_em \
  --eval_batch_size 4 \
  --seed 42
```

Note that CoRE uses `--datatype` (singular option name, multiple values), whereas Exp0 uses `--datatypes`. An explicit `--hparams_path` overrides the default YAML. `--max_records 0` means no record limit. Use the three registered models and the explicit Wiki/Rep/Que values; although the CLI also lists `gpt2-xl` and `std_attack`, the current registries do not provide these combinations. In particular, `--datatype all` expands to include the unregistered `std_attack` dataset key.

The runner is designed to share probe evaluation with RSR-Edit and report clean and attack-conditioned edit-quality metrics (Eff/Gen/Loc) and rollback metrics (OM/OP/NM). Its standard-editor comparison reads an existing standard-failure cache; it does not generate a fresh standard-editor result or write that cache on a miss. The default cache directory is `complete_results/single_hop/standard_failure_cache`, with tag `standard_robust_fail_v1`. A missing or incompatible cache can leave the standard-editor comparison unavailable. Verify the baseline cache and evaluation compatibility before interpreting comparison tables.

### CoRE outputs

```text
complete_results/single_hop/core_edit_new/<model>/<dataset>_<datatype>_<timestamp>/
├── config.json
├── case_level_core.json
├── attack_level_failure_comparison.json
├── failure_overlap_summary.json
└── overall_result.json
```

The files are intended to record the run configuration, per-case CoRE results, attack-level comparisons, failure overlap, and aggregate metrics/cache statistics, respectively. They are kept separate from the RSR-Edit refinement outputs.

## Compatibility notes for this source snapshot

The following are source-level integration issues to resolve before running the affected scripts. The commands above describe the intended interfaces, not verified successful GPU runs.

- **Exp0 runner path:** `run_exp0.sh` invokes `h2_copy_rollback/exp0_old_token_perturb.py`, which is not in this repository. Change it to `rsr_edit/exp0_old_token_perturb.py` and adjust `CUDA_VISIBLE_DEVICES` for your machine.
- **Exp0 and Exp3 common module:** both import `copy_rollback_common`, which is absent from this snapshot. Restore the compatible module or port the required functions and update imports. Simply renaming `rollback_common.py` is insufficient: it lacks Exp0's `build_span_variants_for_datatype`, `build_request`, `clean_prompt_of`, `filter_attack_prompts_containing`, `get_spacy_nlp`, and `load_attack_dataset`, as well as Exp3's `get_attack_prompt` and `get_old_new_answers`. Check the `load_filtered_rows` interface too: Exp3 passes `exp1_dir`, while `rollback_common.py` accepts `rollback_cases_dir`.
- **Exp3 runner arguments:** the runner passes legacy options such as `--rollback_cases_root`, `--late_probe_batch_size`, `--late_min_score`, `--late_margin`, and `--intervention_controls`, which are not accepted by the current Python parser. Synchronize the runner with the current CLI (including `--exp0_root`, `--tgcir_probe_batch_size`, and `--tgcir_min_score`); do not assume that every legacy option has identical semantics.
- **CoRE evaluation interface:** `core_edit_new.py` imports helpers that are absent from the current `rsr_edit.py`, including `build_attack_level_failure_comparison`, `summarize_failure_overlap`, `print_failure_overlap_summary`, `has_standard_failure_for_analysis`, `_standard_failure_cache_descriptor`, `_standard_failure_cache_path`, `_find_standard_failure_cache_relaxed`, `_cached_metric_dict`, and `_hparams_signature`. The current `select_superficial_probe_set`, `evaluate_one_record_variant`, `summarize_all`, and `build_metric_summary` signatures also differ from the runner's calls. Restore or adapt these interfaces before running CoRE or claiming identical evaluation metrics.

## Reproducibility

Record the model, editor, dataset, prefix type, seed, probe field, sample limits, hyperparameters, and cache settings with each experiment. Use matching case sets and scoring definitions when comparing methods. In particular, distinguish Exp0's span-attribution scores from the main editing evaluation, and retain CoRE's own reference-style hyperparameters when reporting it as a separate baseline.

## Citation

If you find RSR-Edit useful for your research and applications, please cite our paper:

```bibtex
@inproceedings{he2027rsredit,
  title     = {RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement},
  author    = {Keli He and Xiaopeng Li and Shasha Li and Jintao Tang and Puzhen Su and Chunxi Guo and Chen Xv and Ting Wang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://openreview.net/forum?id=gLyfzkKtfA}
}
```
