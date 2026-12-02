"""Paper-facing model, dataset, and base-editor registries for RSR-Edit."""

from baselines import (
    apply_AlphaEdit_to_model,
    apply_memit_to_model,
    apply_pmet_to_model,
    apply_r_rome_to_model,
    apply_rome_to_model,
)

# Replace each ``xxx`` value with the corresponding local model directory.
MODEL_NAME_DICT = {
    "llama3-8b-it": "xxx",  # Path to Meta-Llama-3-8B-Instruct.
    "qwen2.5-7b-it": "xxx",  # Path to Qwen2.5-7B-Instruct.
    "qwen2.5-14b-it": "xxx",  # Path to Qwen2.5-14B-Instruct.
}

# CF-a and ZsRE-a prompts used in the paper. The ``*_attack`` suffix is kept
# because it is part of the original dataset filenames.
DATASET_DICT = {
    "counterfact_wiki_attack": "./exp_datas/{model}/counterfact/wiki_attack.json",
    "counterfact_rep_attack": "./exp_datas/{model}/counterfact/rep_attack.json",
    "counterfact_que_attack": "./exp_datas/{model}/counterfact/que_attack.json",
    "zsre_wiki_attack": "./exp_datas/{model}/zsre/wiki_attack.json",
    "zsre_rep_attack": "./exp_datas/{model}/zsre/rep_attack.json",
    "zsre_que_attack": "./exp_datas/{model}/zsre/que_attack.json",
}

ALG_DICT = {
    "rome": apply_rome_to_model,
    "memit": apply_memit_to_model,
    "pmet": apply_pmet_to_model,
    "r_rome": apply_r_rome_to_model,
    "alphaedit": apply_AlphaEdit_to_model,
}
