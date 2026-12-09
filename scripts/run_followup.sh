#!/usr/bin/env bash
# Follow-up runs for the final report, after run_final.sh. Runs in priority order
# and skips anything already finished, so it is safe to stop and restart.
# Usage (inside tmux):  bash scripts/run_followup.sh 2>&1 | tee -a logs/followup.log
#
# 1. NSR-only with unfinished answers penalized (tests our explanation of the collapse).
# 2. Re-evaluate outcome and shuffled runs with per-problem results saved
#    (confidence intervals, per-level breakdown, examples of confident errors).
# 3. Memorization test: the same adapters on 100 problems they were trained on.
# 4. Optional: outcome routing with unfinished answers penalized (seed 0).
set -u
mkdir -p logs runs

STEPS=50
TRAIN="--steps $STEPS --prompts_per_step 8 --group_size 8 --max_new_tokens 1024 --max_level 3 --save_every 25"
EVAL="--n_samples 8 --batch_problems 8 --limit 100"

train() {  # name mode seed route_unfinished
  if [ -f "runs/$1/adapters_step${STEPS}.pt" ]; then echo "== skip train $1 (done)"; return; fi
  echo "== train $1 ($2, seed $3, route_unfinished $4) $(date)"
  python3 scripts/train_grpo.py --mode "$2" --seed "$3" --name "$1" $TRAIN --route_unfinished "$4"
}

evaluate() {  # name split configs
  local out="runs/$1/eval_$2_step${STEPS}_pp.json"
  if [ -f "$out" ]; then echo "== skip eval $1 $2 (done)"; return; fi
  echo "== eval $1 on $2 ($3) $(date)"
  python3 scripts/eval_adapters.py --run "runs/$1" --split "$2" --configs "$3" --tag _pp $EVAL
}

echo "== tests"; python3 -m pytest -q tests || exit 1

# 1. NSR-only with unfinished answers counted as failures.
train nsr_pen_s0 nsr 0 yes;  evaluate nsr_pen_s0 dev S+F

# 2. Per-problem re-evaluation on the 100 dev problems.
evaluate outcome_s0 dev base,S+F,S_only,F_only
evaluate shuffled_s0 dev S+F,S_only,F_only
for s in 1 2; do
  evaluate outcome_s$s dev S+F,S_only,F_only
  evaluate shuffled_s$s dev S+F,S_only,F_only
done

# 3. Memorization: 100 problems each run was trained on.
for s in 0 1 2; do
  evaluate outcome_s$s train S+F,S_only
  evaluate shuffled_s$s train S+F,S_only
done

# 4. Optional: outcome routing with unfinished answers penalized.
train outcome_pen_s0 outcome 0 yes;  evaluate outcome_pen_s0 dev S+F,S_only,F_only

echo "== done $(date)"
