"""Make the final-report figures from the results bundle.

Usage: python make_figures.py RESULTS_DIR OUT_DIR
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

# Fixed colors per condition (validated for colorblind separation).
C = {"outcome": "#6250d6", "shuffled": "#1baf7a", "grpo": "#52514e", "psr": "#eda100", "nsr": "#e34948"}
NAME = {"outcome": "Outcome routing", "shuffled": "Shuffled routing", "grpo": "GRPO (joint)",
        "psr": "PSR-only", "nsr": "NSR-only"}
INK, MUTED = "#0b0b0b", "#52514e"
SEEDS = [0, 1, 2]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.family": "serif", "mathtext.fontset": "cm",
})


def log(run):
    return [json.loads(l) for l in open(os.path.join(RES, "runs", run, "log.jsonl"))]


def ev(run, tag=""):
    return json.load(open(os.path.join(RES, "runs", run, f"eval_dev_step50{tag}.json")))["configs"]


def smooth(x, w=5):
    x = np.asarray(x, float)
    return np.array([x[max(0, i - w + 1): i + 1].mean() for i in range(len(x))])


# ---------- Figure 2: training dynamics ----------
panels = [("reward", "(a) Training reward"), ("format_validity", "(b) Format validity"),
          ("mean_gen_tokens", "(c) Mean generated tokens")]
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.05))
for ax, (key, title) in zip(axes, panels):
    for cond, run, ls, lab in [("grpo", "grpo_s0", "-", "GRPO (joint)"),
                               ("psr", "psr_s0", "--", "PSR-only"),
                               ("nsr", "nsr_s0", "--", "NSR-only"),
                               ("nsr", "nsr_pen_s0", ":", "NSR, unfinished penalized"),
                               ("nsr", "nsr_lr1e5_s0", "-.", "NSR, learning rate $10^{-5}$")]:
        L = log(run)
        ax.plot([r["step"] for r in L], smooth([r[key] for r in L]), color=C[cond], lw=1.3, ls=ls, label=lab)
    for cond in ["outcome", "shuffled"]:
        Y = np.array([smooth([r[key] for r in log(f"{cond}_s{s}")]) for s in SEEDS])
        x = np.arange(1, Y.shape[1] + 1)
        ax.fill_between(x, Y.min(0), Y.max(0), color=C[cond], alpha=0.18, lw=0)
        ax.plot(x, Y.mean(0), color=C[cond], lw=1.6, label=NAME[cond] + " (3 seeds)")
    ax.set_title(title, loc="left")
    ax.set_xlabel("training step")
    ax.set_xlim(1, 50)
axes[2].axhline(1024, color=MUTED, lw=0.8, ls=":")
axes[2].text(49, 1000, "token limit", ha="right", va="top", fontsize=6.5, color=MUTED)
h, l = axes[0].get_legend_handles_labels()
order = [5, 6, 0, 1, 2, 3, 4]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.02), handlelength=2.2)
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.2)
fig.savefig(os.path.join(OUT, "training_final.png"), dpi=300)
plt.close(fig)

# ---------- Figure 3: ablations ----------
CFG = ["S+F", "S_only", "F_only"]
CFG_LABEL = {"S+F": "$S{+}F$", "S_only": "$S$ only", "F_only": "$F$ only"}
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.1), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
groups = [("grpo", [0]), ("outcome", SEEDS), ("shuffled", SEEDS)]
xt, xl = [], []
for gi, (cond, seeds) in enumerate(groups):
    for ci, cfg in enumerate(CFG):
        x = gi * 3.6 + ci
        vals = [ev(f"{cond}_s{s}")[cfg]["pass@k"]["1"] for s in seeds]
        ax.bar(x, np.mean(vals), width=0.72, color=C[cond], alpha=0.30 if cfg != "S+F" else 0.55,
               edgecolor=C[cond], lw=0.9)
        jitter = np.linspace(-0.16, 0.16, len(vals)) if len(vals) > 1 else [0]
        ax.scatter(x + np.asarray(jitter), vals, s=11, color=C[cond], zorder=3, edgecolor="white", lw=0.5)
        xt.append(x)
        xl.append(CFG_LABEL[cfg])
    ax.text(gi * 3.6 + 1, 0.735, NAME[cond], ha="center", fontsize=7.5, color=INK)
base = ev("outcome_s0")["base"]["pass@k"]["1"]
ax.axhline(base, color=MUTED, lw=0.8, ls=":")
ax.text(9.0, base + 0.006, f"base model ({base:.2f})", ha="right", fontsize=6.5, color=MUTED)
ax.set_xticks(xt)
ax.set_xticklabels(xl, fontsize=6.5)
ax.set_ylim(0.35, 0.76)
ax.set_ylabel("pass@1")
ax.set_title("(a) Removing one adapter (dots: seeds)", loc="left")
ax.grid(axis="x", visible=False)

ax = axes[1]
ks = [1, 2, 4, 8]
for cond in ["outcome", "shuffled"]:
    for cfg, ls, mk in [("S_only", "-", "o"), ("F_only", "--", "s")]:
        M = np.array([[ev(f"{cond}_s{s}")[cfg]["pass@k"][str(k)] for k in ks] for s in SEEDS]).mean(0)
        ax.plot(ks, M, color=C[cond], ls=ls, marker=mk, ms=3.5, lw=1.3,
                label=f"{NAME[cond].split()[0]}, {CFG_LABEL[cfg]}")
ax.set_xscale("log", base=2)
ax.set_xticks(ks)
ax.set_xticklabels([str(k) for k in ks])
ax.set_xlabel("$k$ (samples)")
ax.set_ylabel("pass@$k$ (mean of 3 seeds)")
ax.set_title("(b) Single-adapter pass@$k$", loc="left")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(OUT, "ablation.png"), dpi=300)
plt.close(fig)

# ---------- Figure 4: H2 test with bootstrap intervals, and seed swap ----------
def pp(run, split="dev"):
    return json.load(open(os.path.join(RES, "runs", run, f"eval_{split}_step50_pp.json")))["problems"]


PP = {(c, s): pp(f"{c}_s{s}") for c in ["outcome", "shuffled"] for s in SEEDS}


def ce_rate(recs, idx, tau=4):
    return sum(recs[i]["wrong_cluster"] >= tau for i in idx) / len(idx)


def deltas(idx, tau=4):
    o = np.mean([ce_rate(PP["outcome", s]["S_only"], idx, tau) - ce_rate(PP["outcome", s]["S+F"], idx, tau) for s in SEEDS])
    sh = np.mean([(ce_rate(PP["shuffled", s]["S_only"], idx, tau) + ce_rate(PP["shuffled", s]["F_only"], idx, tau)) / 2
                  - ce_rate(PP["shuffled", s]["S+F"], idx, tau) for s in SEEDS])
    return 100 * o, 100 * sh, 100 * (o - sh)


rng = np.random.default_rng(0)
N = 100
point = deltas(list(range(N)))
boot = np.array([deltas(list(rng.integers(0, N, N))) for _ in range(5000)])
lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)

PP_DEV = PP
PP = {(c, s): pp(f"{c}_s{s}", "math500") for c in ["outcome", "shuffled"] for s in SEEDS}
N5 = 500
point5 = deltas(list(range(N5)))
boot5 = np.array([deltas(list(rng.integers(0, N5, N5))) for _ in range(2000)])
lo5, hi5 = np.percentile(boot5, 2.5, axis=0), np.percentile(boot5, 97.5, axis=0)
PP = PP_DEV
json.dump({"dev": [list(point), list(lo), list(hi)], "math500": [list(point5), list(lo5), list(hi5)]},
          open(os.path.join(OUT, "h2_bootstrap.json"), "w"))
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.1), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
labels = ["Outcome:\nremove $F$", "Shuffled:\nremove either", "Difference\n(H2 test)"]
cols = [C["outcome"], C["shuffled"], INK]
for i in range(3):
    for j, (pt, l, h, alpha, lab) in enumerate([(point, lo, hi, 0.3, "100 dev problems"), (point5, lo5, hi5, 0.8, "MATH500 test (500)")]):
        x = i + (j - 0.5) * 0.36
        ax.bar(x, pt[i], width=0.32, color=cols[i], alpha=alpha, edgecolor=cols[i], lw=0.8)
        ax.errorbar(x, pt[i], yerr=[[pt[i] - l[i]], [h[i] - pt[i]]], color=INK, capsize=3, lw=0.9)
ax.axhline(0, color=INK, lw=0.7)
ax.set_xticks(range(3))
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel(r"$\Delta$ CE$_4$ (percentage points)")
ax.set_title(r"(a) Removing an adapter: change in CE$_4$", loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#888888", alpha=0.3, label="100 dev problems"), Patch(color="#888888", alpha=0.85, label="MATH500 test (500 problems)")],
          frameon=False, fontsize=6.5, loc="upper center", ncol=2)
ax.set_ylim(-1.6, 4.0)
ax.grid(axis="x", visible=False)

ax = axes[1]
pairs = [(0, 1), (1, 2), (2, 0)]
for ci, cond in enumerate(["outcome", "shuffled"]):
    d = [ev(f"{cond}_s{a}", f"_Ffrom-{cond}_s{b}")["S+F"]["pass@k"]["1"] - ev(f"{cond}_s{a}")["S+F"]["pass@k"]["1"]
         for a, b in pairs]
    x = np.arange(3) + (ci - 0.5) * 0.36
    ax.bar(x, d, width=0.32, color=C[cond], alpha=0.75, label=f"{NAME[cond]} (mean {np.mean(d):+.3f})")
ax.axhline(0, color=INK, lw=0.7)
ax.set_xticks(range(3))
ax.set_xticklabels([f"$S_{a}$ + $F_{b}$" for a, b in pairs])
ax.set_ylabel(r"$\Delta$ pass@1 vs. matched pair")
ax.set_ylim(-0.03, 0.045)
ax.set_title("(b) Seed swap", loc="left")
ax.legend(frameon=False, loc="upper left", fontsize=6.5)
ax.grid(axis="x", visible=False)
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(OUT, "h2_swap.png"), dpi=300)
plt.close(fig)

# ---------- Figure 5: where confident errors happen ----------
cols5 = [(c, s, cfg) for c in ["outcome", "shuffled"] for s in SEEDS for cfg in ["S+F", "S_only", "F_only"]]
probs = sorted({i for k in cols5 for i in range(N) if PP[k[:2]][k[2]][i]["wrong_cluster"] >= 4})
count = {i: sum(PP[k[:2]][k[2]][i]["wrong_cluster"] >= 4 for k in cols5) for i in probs}
probs.sort(key=lambda i: (-count[i], i))
M = np.array([[PP[k[:2]][k[2]][i]["wrong_cluster"] for k in cols5] for i in probs])
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4), gridspec_kw={"width_ratios": [2.1, 1]})
ax = axes[0]
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#d9d4f5", "#6250d6", "#1f1673"])
ax.imshow(M, cmap=cmap, vmin=0, vmax=8, aspect="auto")
for r in range(M.shape[0]):
    for c in range(M.shape[1]):
        if M[r, c] >= 4:
            ax.text(c, r, str(M[r, c]), ha="center", va="center", fontsize=6, color="white")
ax.set_xticks(range(len(cols5)))
ax.set_xticklabels([{"S+F": "SF", "S_only": "S", "F_only": "F"}[k[2]] for k in cols5], fontsize=6)
for g, (c, s) in enumerate([(c, s) for c in ["outcome", "shuffled"] for s in SEEDS]):
    ax.text(g * 3 + 1, -1.0, f"{c[:3]}. s{s}", ha="center", fontsize=6, color=C[c])
    if g:
        ax.axvline(g * 3 - 0.5, color="#bbbbbb", lw=0.6)
ax.axvline(8.5, color=INK, lw=1)
base = pp("outcome_s0")["base"]
ax.set_yticks(range(len(probs)))
ax.set_yticklabels([f"P{i} (L{str(base[i]['level']).split()[-1]})" for i in probs], fontsize=6)
ax.grid(False)
ax.set_title("(a) Largest same-wrong-answer group, per problem and model", loc="left", pad=12)
ax = axes[1]
lo13 = [i for i in range(N) if str(base[i]["level"]).split()[-1] in "123"]
x = np.arange(2)
for j, (c, off) in enumerate([("outcome", -0.2), ("shuffled", 0.2)]):
    tr = [sum(sum(r["wrong_cluster"] >= 4 for r in pp(f"{c}_s{s}", "train")[cfg]) for s in SEEDS) / 3 for cfg in ["S+F", "S_only"]]
    dv = [sum(ce_rate(PP[c, s][cfg], lo13) for s in SEEDS) / 3 * 100 for cfg in ["S+F", "S_only"]]
    ax.bar(x + off - 0.09, tr, width=0.17, color=C[c], alpha=0.8, label=f"{NAME[c].split()[0]}, trained-on")
    ax.bar(x + off + 0.09, dv, width=0.17, color=C[c], alpha=0.3, edgecolor=C[c], lw=0.8, label=f"{NAME[c].split()[0]}, unseen")
    for xi, v in zip(x + off + 0.09, dv):
        if v == 0:
            ax.text(xi, 0.05, "0", ha="center", fontsize=6, color=C[c])
ax.set_xticks(x)
ax.set_xticklabels(["$S{+}F$", "$S$ only"])
ax.set_ylabel(r"CE$_4$ (% of problems)")
ax.set_title("(b) Trained-on vs. unseen", loc="left")
ax.set_ylim(0, 5.2)
ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1)
ax.grid(axis="x", visible=False)
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(OUT, "error_map.png"), dpi=300)
plt.close(fig)
print("ok", probs, count)
