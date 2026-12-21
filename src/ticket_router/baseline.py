"""Classical baseline: TF-IDF + logistic regression on the same training subsets and test rows.

It answers the question a reviewer should ask: does this task need an LLM at all?
"""

import argparse
import json
from pathlib import Path

from . import load_config
from .data import read_jsonl, sample_per_class
from .evaluate import score
from .taxonomy import INTENT_TO_QUEUE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--per-class", type=int, nargs="+", default=[2, 10, 30, 0], help="0 = all training rows")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    cfg = load_config(args.config)
    data_dir = Path(cfg["data"]["dir"])
    train = read_jsonl(data_dir / "train.jsonl")
    rows = read_jsonl(data_dir / "test.jsonl")[: args.n or cfg["eval"]["n_test"]]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in args.per_class:
        subset = sample_per_class(train, k or None)
        clf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(C=20, max_iter=2000),
        )
        clf.fit([r["text"] for r in subset], [r["intent"] for r in subset])
        intents = clf.predict([r["text"] for r in rows])
        preds = [{"intent": i, "queue": INTENT_TO_QUEUE[i], "valid_json": True} for i in intents]
        name = f"tfidf_logreg_{k or 'all'}"
        metrics = {"name": name, "method": "tfidf_logreg", "per_class": k or None, "train_rows": len(subset), **score(rows, preds)}
        (out_dir / f"{name}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(name, f"train_rows={len(subset)}", f"intent_acc={metrics['intent_accuracy']:.3f}")


if __name__ == "__main__":
    main()
