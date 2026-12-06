"""Coherence check: does training or removing an adapter damage the model outside math?

For each configuration (base, S+F, S only, F only) we measure
  1. cross-entropy (and perplexity) on general text: WikiText-2 test passages,
  2. exact-match accuracy on a small TriviaQA subset (general knowledge),
  3. how large each adapter's output is relative to the frozen MLP's output
     (mean L2 norm per token on the WikiText passages, with both adapters on).

Example:
    python scripts/eval_coherence.py --run runs/outcome_s0

Writes runs/<name>/coherence_step<k>.json.
"""

import argparse
import json
import math
import os
import re
import string
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from adapters import adapter_modules, attach_adapters, load_adapter_state_dict, set_adapter_scales  # noqa: E402
from eval_adapters import CONFIGS, latest_checkpoint  # noqa: E402
from train_grpo import pick_dtype  # noqa: E402

TRIVIA_SHOTS = [
    ("What is the capital of France?", "Paris"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
]


# ----- data (separate functions so tests can replace them) -----

def load_wikitext_text():
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "".join(ds["text"])


def load_trivia(n):
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    ds = ds.select(range(min(n, len(ds))))
    return [{"question": ex["question"], "aliases": ex["answer"]["normalized_aliases"]} for ex in ds]


def wikitext_chunks(tok, n_chunks, chunk_len):
    ids = tok(load_wikitext_text(), return_tensors="pt")["input_ids"][0]
    n = min(n_chunks, len(ids) // chunk_len)
    if n == 0:
        raise ValueError("WikiText text is shorter than one chunk")
    return [ids[i * chunk_len: (i + 1) * chunk_len] for i in range(n)]


# ----- metrics -----

def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def trivia_correct(prediction, aliases):
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(a) for a in aliases)


@torch.no_grad()
def wikitext_cross_entropy(model, chunks, batch_size, device):
    """Mean next-token cross-entropy (nats) over all tokens of all chunks."""
    total, count = 0.0, 0
    for i in range(0, len(chunks), batch_size):
        ids = torch.stack(chunks[i: i + batch_size]).to(device)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum")
        total += nll.item()
        count += ids[:, 1:].numel()
    return total / count


@torch.no_grad()
def trivia_accuracy(model, tok, items, batch_size, device):
    shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in TRIVIA_SHOTS)
    correct, examples = 0, []
    for i in range(0, len(items), batch_size):
        chunk = items[i: i + batch_size]
        prompts = [shots + f"Question: {ex['question']}\nAnswer:" for ex in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for ex, t in zip(chunk, texts):
            pred = t.strip().split("\n")[0].strip()
            ok = trivia_correct(pred, ex["aliases"])
            correct += ok
            if len(examples) < 5:
                examples.append({"question": ex["question"], "prediction": pred, "correct": ok})
    return correct / max(1, len(items)), examples


@torch.no_grad()
def adapter_output_norms(model, chunks, batch_size, device):
    """Mean per-token L2 norm of MLP(h), S(h) and F(h) over all blocks, both adapters on."""
    sums = {"mlp": 0.0, "S": 0.0, "F": 0.0}
    counts = {"mlp": 0, "S": 0, "F": 0}
    hooks = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            norms = output.float().norm(dim=-1)
            sums[name] += norms.sum().item()
            counts[name] += norms.numel()
        return hook

    for m in adapter_modules(model):
        hooks += [m.mlp.register_forward_hook(make_hook("mlp")),
                  m.S.register_forward_hook(make_hook("S")),
                  m.F.register_forward_hook(make_hook("F"))]
    set_adapter_scales(model, 1.0, 1.0)
    try:
        for i in range(0, len(chunks), batch_size):
            model(input_ids=torch.stack(chunks[i: i + batch_size]).to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    mean = {k: sums[k] / max(1, counts[k]) for k in sums}
    return {"mean_norm": mean,
            "S_over_mlp": mean["S"] / mean["mlp"],
            "F_over_mlp": mean["F"] / mean["mlp"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--configs", default="base,S+F,S_only,F_only")
    p.add_argument("--n_chunks", type=int, default=200, help="WikiText passages of --chunk_len tokens")
    p.add_argument("--chunk_len", type=int, default=512)
    p.add_argument("--n_trivia", type=int, default=200, help="0 to skip TriviaQA")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    args = p.parse_args()

    cfg = json.load(open(os.path.join(args.run, "config.json")))
    ckpt = args.checkpoint or latest_checkpoint(args.run)
    step = int(re.search(r"step(\d+)", ckpt).group(1))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=pick_dtype(args.dtype)).to(device)
    model.eval()
    attach_adapters(model, width=cfg["adapter_width"])
    load_adapter_state_dict(model, torch.load(ckpt, map_location="cpu"))

    chunks = wikitext_chunks(tok, args.n_chunks, args.chunk_len)
    n = len(chunks)
    trivia = load_trivia(args.n_trivia) if args.n_trivia > 0 else []

    results = {"run": args.run, "checkpoint": ckpt, "step": step,
               "wikitext_tokens": n * args.chunk_len, "n_trivia": len(trivia), "configs": {}}
    for name in args.configs.split(","):
        t0 = time.time()
        set_adapter_scales(model, *CONFIGS[name])
        ce = wikitext_cross_entropy(model, chunks, args.batch_size, device)
        r = {"wikitext_ce": round(ce, 4), "wikitext_ppl": round(math.exp(ce), 3)}
        if trivia:
            acc, examples = trivia_accuracy(model, tok, trivia, args.batch_size, device)
            r["trivia_em"] = round(acc, 4)
            r["trivia_examples"] = examples
        r["minutes"] = round((time.time() - t0) / 60, 1)
        results["configs"][name] = r
        print(f"{name:8s} wikitext CE {ce:.4f} (ppl {math.exp(ce):.2f})"
              + (f"  trivia EM {r['trivia_em']:.3f}" if trivia else "") + f"  ({r['minutes']} min)", flush=True)

    results["adapter_norms"] = adapter_output_norms(model, chunks[: max(1, n // 4)], args.batch_size, device)
    print("adapter/MLP output norm ratio: S {S_over_mlp:.3f}  F {F_over_mlp:.3f}".format(**results["adapter_norms"]))

    out = os.path.join(args.run, f"coherence_step{step}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
