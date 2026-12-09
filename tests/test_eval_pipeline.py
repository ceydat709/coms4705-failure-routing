"""End-to-end test: train 2 steps on a tiny random model, then evaluate it with
per-problem saving on the dev split and on the problems it was trained on.
Runs on CPU in a few seconds, with no downloads. Run: python -m pytest tests/ -q"""

import json
import os
import random
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("math_verify")

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import data  # noqa: E402

WORDS = ["the", "answer", "is", "\\boxed{1}", "\\boxed{2}", "1", "2", "+", "=", "so"]
SPECIALS = ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "[UNK]"]


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {w: i for i, w in enumerate(SPECIALS + WORDS + ["system", "user", "assistant", "Q"])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="[UNK]", eos_token="<|endoftext|>", pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_end|>", "<|im_start|>"])
    tok.chat_template = ("{% for m in messages %}<|im_start|> {{ m['role'] }} Q <|im_end|> {% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")
    tok.padding_side = "left"
    return tok, len(vocab)


def fake_examples(n, prefix):
    return [{"problem": f"{prefix} problem {i}", "solution": "", "answer": str(1 + i % 2),
             "subject": ["Algebra", "Geometry"][i % 2], "level": f"Level {1 + i % 5}"} for i in range(n)]


@pytest.fixture
def patched(monkeypatch, tmp_path):
    tok, vocab = tiny_tokenizer()

    def tiny_model(*a, **k):
        torch.manual_seed(0)
        cfg = transformers.Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                       max_position_embeddings=128, eos_token_id=0)
        return transformers.Qwen2ForCausalLM(cfg)

    train, dev = fake_examples(60, "train"), fake_examples(12, "dev")
    monkeypatch.setattr(data, "load_math_train_dev", lambda *a, **k: ([dict(e) for e in train], [dict(e) for e in dev]))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", tiny_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    import eval_adapters
    import train_grpo
    monkeypatch.setattr(train_grpo, "load_math_train_dev", data.load_math_train_dev)
    monkeypatch.setattr(eval_adapters, "load_math_train_dev", data.load_math_train_dev)
    monkeypatch.chdir(tmp_path)
    return train_grpo, eval_adapters, train


def run_main(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x"] + argv)
    module.main()


def test_train_then_eval_saves_per_problem_results(patched, monkeypatch):
    train_grpo, eval_adapters, train = patched
    run_main(train_grpo, ["--mode", "nsr", "--name", "t", "--steps", "2", "--prompts_per_step", "3",
                          "--group_size", "2", "--max_new_tokens", "6", "--max_level", "3",
                          "--save_every", "2", "--route_unfinished", "yes", "--dtype", "float32",
                          "--no_grad_checkpointing"], monkeypatch)
    assert os.path.exists("runs/t/adapters_step2.pt")

    # Dev split, per-problem records.
    run_main(eval_adapters, ["--run", "runs/t", "--split", "dev", "--limit", "5", "--n_samples", "2",
                             "--batch_problems", "2", "--configs", "S+F,S_only", "--tag", "_pp",
                             "--dtype", "float32"], monkeypatch)
    res = json.load(open("runs/t/eval_dev_step2_pp.json"))
    assert set(res["problems"]) == {"S+F", "S_only"}
    recs = res["problems"]["S_only"]
    assert [r["idx"] for r in recs] == list(range(5))
    assert all(len(r["correct"]) == 2 and len(r["answers"]) == 2 for r in recs)
    assert recs[0]["subject"] == "Algebra" and recs[0]["level"] == "Level 1"
    lines = [json.loads(l) for l in open("runs/t/samples_dev_step2_pp.jsonl")]
    assert len(lines) == 10 and len(lines[0]["texts"]) == 2

    # Train split = the problems the run trained on, in the order it saw them.
    run_main(eval_adapters, ["--run", "runs/t", "--split", "train", "--limit", "6", "--n_samples", "2",
                             "--batch_problems", "3", "--configs", "S+F", "--tag", "_pp",
                             "--dtype", "float32"], monkeypatch)
    seen = [json.loads(l)["problem"] for l in open("runs/t/samples.jsonl")]  # batch[0] of each step
    evald = [json.loads(l)["problem"] for l in open("runs/t/samples_train_step2_pp.jsonl")]
    assert evald[0] == seen[0] and evald[3] == seen[1]
    order = data.training_order([dict(e) for e in train], 3, random.Random(0))
    assert evald == [e["problem"] for e in order[:6]]

    # Asking for more training problems than were seen is an error.
    with pytest.raises(ValueError):
        run_main(eval_adapters, ["--run", "runs/t", "--split", "train", "--limit", "7", "--n_samples", "2",
                                 "--configs", "S+F", "--dtype", "float32"], monkeypatch)
