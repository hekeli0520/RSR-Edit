export CUDA_VISIBLE_DEVICES=5

python h2_copy_rollback/exp0_old_token_perturb.py \
  --model qwen2.5-7b-it \
  --editor memit \
  --dataset counterfact \
  --datatypes wiki_attack rep_attack que_attack \
  --max_samples 50 \
  --seed 42
