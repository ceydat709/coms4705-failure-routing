"""Recompute the report's numbers from saved evaluation results.

Usage: python scripts/analyze_results.py results/final

Prints: the main results table (dev set), the H2 test with bootstrap intervals
(dev and MATH500), the error-type table and its bootstrap, the memorization
check, and where confident errors fall.
"""
import json
import os
import random
import statistics as st
import sys
from math import comb

RES = sys.argv[1] if len(sys.argv) > 1 else "results/final"
SEEDS = [0, 1, 2]
CONDS = ["outcome", "shuffled"]


def load(run, split="dev", tag="_pp"):
    path = os.path.join(RES, "runs", run, f"eval_{split}_step50{tag}.json")
    if not os.path.exists(path):
        path = os.path.join(RES, "runs", run, f"eval_{split}_step50.json")
    return json.load(open(path))


def coherence(run):
    path = os.path.join(RES, "runs", run, "coherence_step50.json")
    return json.load(open(path))["configs"] if os.path.exists(path) else None


def fisher(a, n1, b, n2):
    """Two-sided Fisher's exact test for a/n1 vs b/n2."""
    k, n = a + b, n1 + n2
    p = lambda x: comb(n1, x) * comb(n2, k - x) / comb(n, k)
    p0 = p(a)
    return sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= p0 * (1 + 1e-9))


def kind(answer, correct):
    """Each sample is exactly one of: correct, wrong boxed answer, no boxed answer."""
    if correct:
        return "correct"
    return "no_answer" if answer is None else "wrong_answer"


def main_table():
    print("== Main results (100 dev problems)")
    rows = [("base", ["outcome_s0"], "base"), ("grpo", ["grpo_s0"], None)]
    rows += [(c, [f"{c}_s{s}" for s in SEEDS], None) for c in CONDS]
    rows += [(r, [r], None) for r in ["outcome_lr1e5_s0", "shuffled_lr1e5_s0"]]
    rows += [(r, [r], "S+F") for r in ["psr_s0", "nsr_s0", "nsr_lr1e5_s0"]]
    for name, runs, only in rows:
        for cfg in ([only] if only else ["S+F", "S_only", "F_only"]):
            E = [load(r)["configs"][cfg] for r in runs]
            C = [coherence(r) for r in runs]
            p1 = [e["pass@k"]["1"] for e in E]
            sd = st.stdev(p1) if len(p1) > 1 else 0.0
            wiki = st.mean(c[cfg]["wikitext_ce"] for c in C) if all(C) else float("nan")
            print(f"  {name:18s} {cfg:7s} pass@1 {st.mean(p1):.3f}+-{sd:.3f}  pass@8 {st.mean(e['pass@k']['8'] for e in E):.2f}"
                  f"  CE4 {100 * st.mean(e['confident_error_rate']['4'] for e in E):.1f}%"
                  f"  format {st.mean(e['format_validity'] for e in E):.3f}  WikiText {wiki:.3f}")


def bootstrap(P, n, stat, reps=2000, seed=0):
    rng = random.Random(seed)
    point = stat(P, list(range(n)))
    boots = [stat(P, [rng.randrange(n) for _ in range(n)]) for _ in range(reps)]
    out = []
    for j in range(len(point)):
        v = sorted(b[j] for b in boots)
        out.append((point[j], v[int(0.025 * reps)], v[int(0.975 * reps) - 1]))
    return out


def removal_effect(P, idx, rate):
    """Outcome: remove F. Shuffled: remove either adapter (S and F are interchangeable)."""
    o = st.mean(rate(P["outcome", s]["S_only"], idx) - rate(P["outcome", s]["S+F"], idx) for s in SEEDS)
    sh = st.mean((rate(P["shuffled", s]["S_only"], idx) + rate(P["shuffled", s]["F_only"], idx)) / 2
                 - rate(P["shuffled", s]["S+F"], idx) for s in SEEDS)
    return [100 * o, 100 * sh, 100 * (o - sh)]


def h2_and_errors():
    for split, n in [("dev", 100), ("math500", 500)]:
        P = {(c, s): load(f"{c}_s{s}", split)["problems"] for c in CONDS for s in SEEDS}
        for tau in [4, 5]:
            ce = lambda recs, idx, t=tau: sum(recs[i]["wrong_cluster"] >= t for i in idx) / len(idx)
            res = bootstrap(P, n, lambda P_, idx: removal_effect(P_, idx, ce))
            print(f"== H2 on {split}, CE_{tau}: change when an adapter is removed (points, 95% CI)")
            for lab, (pt, lo, hi) in zip(["outcome, remove F", "shuffled, remove either", "difference"], res):
                print(f"  {lab:24s} {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        for k in ["no_answer", "wrong_answer"]:
            rate = lambda recs, idx, k=k: sum(kind(a, c) == k for i in idx
                                               for a, c in zip(recs[i]["answers"], recs[i]["correct"])) / (8 * len(idx))
            res = bootstrap(P, n, lambda P_, idx: removal_effect(P_, idx, rate))
            print(f"== Error analysis on {split}, share of '{k}' samples (points, 95% CI)")
            for lab, (pt, lo, hi) in zip(["outcome, remove F", "shuffled, remove either", "difference"], res):
                print(f"  {lab:24s} {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        if split == "dev":
            print("== Error-type table (dev, % of samples)")
            for c in CONDS:
                for cfg in ["S+F", "S_only", "F_only"]:
                    cnt = {"correct": 0, "wrong_answer": 0, "no_answer": 0}
                    for s in SEEDS:
                        for r in P[c, s][cfg]:
                            for a, ok in zip(r["answers"], r["correct"]):
                                cnt[kind(a, ok)] += 1
                    tot = sum(cnt.values())
                    print(f"  {c:9s} {cfg:7s} " + "  ".join(f"{k} {100 * v / tot:.1f}" for k, v in cnt.items()))


def memorization():
    print("== Memorization: CE4 on 100 trained-on problems vs unseen dev problems of levels 1-3")
    totals = {}
    for c in CONDS:
        dev = {s: load(f"{c}_s{s}")["problems"] for s in SEEDS}
        low = [i for i, r in enumerate(dev[0]["S+F"]) if str(r["level"]).split()[-1] in "123"]
        for cfg in ["S+F", "S_only"]:
            tr = sum(r["wrong_cluster"] >= 4 for s in SEEDS for r in load(f"{c}_s{s}", "train")["problems"][cfg])
            dv = sum(dev[s][cfg][i]["wrong_cluster"] >= 4 for s in SEEDS for i in low)
            totals[c, cfg] = (tr, dv, 3 * len(low))
            print(f"  {c:9s} {cfg:7s} trained-on {tr}/300   unseen {dv}/{3 * len(low)}")
    a = sum(totals[c, "S+F"][0] for c in CONDS)
    b = sum(totals[c, "S+F"][1] for c in CONDS)
    m = sum(totals[c, "S+F"][2] for c in CONDS)
    print(f"  pooled S+F: {a}/600 vs {b}/{m}, Fisher p = {fisher(a, 600, b, m):.4f}")


if __name__ == "__main__":
    main_table()
    h2_and_errors()
    memorization()
