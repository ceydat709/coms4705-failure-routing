#!/usr/bin/env bash
# Extra runs for the final report, after run_followup.sh. Runs in priority order
# and skips anything already finished, so it is safe to stop and restart.
# Usage (inside tmux):  bash scripts/run_extra.sh 2>&1 | tee -a logs/extra.log
#
# 1. Seed 0: outcome and shuffled adapters on the full MATH500 test set
#    (500 problems, per-problem results saved). About 13 hours.
# 2. Outcome and shuffled routing at learning rate 1e-5 (seed 0), where
#    failure-only updates are stable, evaluated on the dev problems. About 7 hours.
# 3. Seeds 1 and 2 on MATH500. About 26 hours.
set -u
mkdir -p logs runs

STEPS=50
TRAIN="--steps $STEPS --prompts_per_step 8 --group_size 8 --max_new_tokens 1024 --max_level 3 --save_every 25 --route_unfinished no"
CONFIGS="S+F,S_only,F_only"

train_lr() {  # name mode seed lr
  if [ -f "runs/$1/adapters_step${STEPS}.pt" ]; then echo "== skip train $1 (done)"; return; fi
  echo "== train $1 ($2, seed $3, lr $4) $(date)"
  python3 scripts/train_grpo.py --mode "$2" --seed "$3" --name "$1" $TRAIN --lr "$4"
}

evaluate() {  # name split limit
  local out="runs/$1/eval_$2_step${STEPS}_pp.json"
  if [ -f "$out" ]; then echo "== skip eval $1 $2 (done)"; return; fi
  echo "== eval $1 on $2 ($3 problems) $(date)"
  python3 scripts/eval_adapters.py --run "runs/$1" --split "$2" --configs "$CONFIGS" --tag _pp \
    --n_samples 8 --batch_problems 8 --limit "$3"
}

echo "== tests"; python3 -m pytest -q tests || exit 1
python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "== no GPU, stopping"; exit 1; }

# 1. MATH500, seed 0.
evaluate outcome_s0 math500 500
evaluate shuffled_s0 math500 500

# 2. Lower learning rate.
train_lr outcome_lr1e5_s0 outcome 0 1e-5;   evaluate outcome_lr1e5_s0 dev 100
train_lr shuffled_lr1e5_s0 random 0 1e-5;   evaluate shuffled_lr1e5_s0 dev 100

# 3. MATH500, seeds 1 and 2.
for s in 1 2; do
  evaluate outcome_s$s math500 500
  evaluate shuffled_s$s math500 500
done

echo "== done $(date)"
