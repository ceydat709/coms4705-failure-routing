#!/usr/bin/env bash
# Final-report runs on one GPU. Runs in priority order and skips anything already
# finished, so it is safe to stop and restart.
# Usage (inside tmux):  bash scripts/run_final.sh 2>&1 | tee -a logs/final.log
set -u
mkdir -p logs runs

STEPS=${STEPS:-50}
TOK=${TOK:-1024}
EVAL_N=${EVAL_N:-100}
TRAIN="--steps $STEPS --prompts_per_step 8 --group_size 8 --max_new_tokens $TOK --max_level 3 --save_every 25 --route_unfinished no"
CKPT="adapters_step${STEPS}.pt"

train() {  # name mode seed
  if [ -f "runs/$1/$CKPT" ]; then echo "== skip train $1 (done)"; return; fi
  echo "== train $1 ($2, seed $3) $(date)"
  python3 scripts/train_grpo.py --mode "$2" --seed "$3" --name "$1" $TRAIN
}

evaluate() {  # name [configs]
  local configs=${2:-S+F,S_only,F_only}
  if [ ! -f "runs/$1/eval_dev_step${STEPS}.json" ]; then
    echo "== eval $1 $(date)"
    python3 scripts/eval_adapters.py --run "runs/$1" --split dev --limit "$EVAL_N" \
      --n_samples 8 --batch_problems 8 --configs "$configs"
  fi
  if [ ! -f "runs/$1/coherence_step${STEPS}.json" ]; then
    echo "== coherence $1 $(date)"
    python3 scripts/eval_coherence.py --run "runs/$1"
  fi
}

swap() {  # S-run F-run
  if [ -f "runs/$1/eval_dev_step${STEPS}_Ffrom-$2.json" ]; then echo "== skip swap $1 <- $2"; return; fi
  echo "== seed swap: S from $1, F from $2 $(date)"
  python3 scripts/eval_adapters.py --run "runs/$1" --swap_F_from "runs/$2" --split dev \
    --limit "$EVAL_N" --n_samples 8 --batch_problems 8 --configs S+F
}

echo "== tests"; python3 -m pytest -q tests || exit 1

# 1. Main comparison (seed 0). The first run also evaluates the base model once.
train outcome_s0 outcome 0;  evaluate outcome_s0 base,S+F,S_only,F_only
train shuffled_s0 random 0;  evaluate shuffled_s0
train grpo_s0 grpo 0;        evaluate grpo_s0
train nsr_s0 nsr 0;          evaluate nsr_s0 S+F
train psr_s0 psr 0;          evaluate psr_s0 S+F
# 2. More seeds for the two conditions the hypothesis compares.
for s in 1 2; do
  train outcome_s$s outcome $s;  evaluate outcome_s$s
  train shuffled_s$s random $s;  evaluate shuffled_s$s
done
# 3. Seed swap: S from one seed with F from another (no training).
for cond in outcome shuffled; do
  swap ${cond}_s0 ${cond}_s1; swap ${cond}_s1 ${cond}_s2; swap ${cond}_s2 ${cond}_s0
done

python3 scripts/plot_training.py runs/grpo_s0 runs/outcome_s0 runs/shuffled_s0 --out figures/training_final.png
echo "== done $(date)"
