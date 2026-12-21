"""Score one method on the held-out test rows.

Methods (all use the same base model, test rows and greedy decoding):
  zero_shot  un-tuned model, system prompt lists the full taxonomy
  few_shot   zero_shot + one worked example per intent (77 examples) in the system prompt
  retrieval  zero_shot + the k most similar labelled tickets (TF-IDF) in the user turn
  finetuned  LoRA adapter, short system prompt with no taxonomy
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import load_config
from .data import read_jsonl, sample_per_class
from .modeling import Generator, load_model, load_tokenizer, render
from .prompts import ft_messages, parse_output, prompted_messages, prompted_system
from .taxonomy import INTENT_TO_QUEUE


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def score(rows: list[dict], preds: list[dict]) -> dict:
    n = len(rows)
    intent_ok = sum(p["intent"] == r["intent"] for r, p in zip(rows, preds))
    lo, hi = wilson(intent_ok, n)
    return {
        "n": n,
        "intent_accuracy": intent_ok / n,
        "intent_accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "queue_accuracy": sum(p["queue"] == r["queue"] for r, p in zip(rows, preds)) / n,
        "both_correct": sum(p["queue"] == r["queue"] and p["intent"] == r["intent"] for r, p in zip(rows, preds)) / n,
        "valid_json": sum(p["valid_json"] for p in preds) / n,
        "intent_in_taxonomy": sum(p["intent"] in INTENT_TO_QUEUE for p in preds) / n,
    }


class Retriever:
    def __init__(self, pool: list[dict], k: int):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.pool, self.k = pool, k
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(r["text"] for r in pool)

    def __call__(self, text: str) -> list[dict]:
        sims = (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()
        top = sims.argsort()[::-1][: self.k]
        return [self.pool[i] for i in top[::-1]]  # most similar last, next to the question


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--method", required=True, choices=["zero_shot", "few_shot", "retrieval", "finetuned"])
    parser.add_argument("--adapter", help="adapter directory (finetuned)")
    parser.add_argument("--pool-per-class", type=int, default=None, help="labelled rows per intent the retriever may use")
    parser.add_argument("--n", type=int, default=None, help="test rows (default: eval.n_test)")
    parser.add_argument("--name", help="result file name (default: method)")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.set_num_threads(cfg["train"]["threads"])
    data_dir = Path(cfg["data"]["dir"])
    rows = read_jsonl(data_dir / "test.jsonl")[: args.n or cfg["eval"]["n_test"]]
    train = read_jsonl(data_dir / "train.jsonl")

    tok = load_tokenizer(cfg["model"]["base"])
    if args.method == "finetuned" and not args.adapter:
        parser.error("--adapter is required for finetuned")
    model = load_model(cfg["model"]["base"], args.adapter if args.method == "finetuned" else None)
    gen = Generator(model, tok, cfg["model"]["max_new_tokens"])

    retriever = None
    if args.method == "finetuned":
        build = ft_messages
    else:
        examples = sample_per_class(train, 1) if args.method == "few_shot" else None
        system = prompted_system(examples)
        if args.method == "retrieval":
            retriever = Retriever(sample_per_class(train, args.pool_per_class), cfg["eval"]["retrieval_k"])

        def build(text: str) -> list[dict]:
            return prompted_messages(text, system, retriever(text) if retriever else None)

    cached = gen.set_prefix(render(tok, build("first probe")), render(tok, build("second probe")))
    print(f"{args.method}: {len(rows)} test rows, {cached} prompt tokens cached", flush=True)

    preds, prompt_tokens, start = [], 0, time.time()
    for i, row in enumerate(rows, 1):
        raw, n_tokens = gen.generate(render(tok, build(row["text"])))
        prompt_tokens += n_tokens
        preds.append({**parse_output(raw), "raw": raw})
        if i % 25 == 0:
            done = score(rows[:i], preds)
            print(f"  {i}/{len(rows)} intent_acc={done['intent_accuracy']:.3f} {(time.time() - start) / i:.2f}s/ticket", flush=True)
    seconds = time.time() - start

    name = args.name or args.method
    metrics = {
        "name": name, "method": args.method, "base_model": cfg["model"]["base"],
        "adapter": args.adapter, "pool_per_class": args.pool_per_class,
        **score(rows, preds),
        "mean_prompt_tokens": round(prompt_tokens / len(rows), 1),
        "seconds_per_ticket": round(seconds / len(rows), 3),
    }
    if args.adapter and (Path(args.adapter) / "train_summary.json").exists():
        metrics["train"] = json.loads((Path(args.adapter) / "train_summary.json").read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out_dir / "predictions" / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for row, pred in zip(rows, preds):
            f.write(json.dumps({"text": row["text"], "gold": row["intent"], **pred}, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
