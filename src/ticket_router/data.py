"""Download Banking77, clean it, and write train / val / test JSONL files.

Leak control: texts are normalized and deduplicated, and any test text that also
appears in train is dropped from test. Validation rows are carved out of the official
train split. Every file is shuffled once with a fixed seed, so "the first n rows" is a
stable random sample everywhere else in the code.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import load_config
from .taxonomy import INTENT_TO_QUEUE, normalize_intent


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def dedup_key(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", norm_text(text).lower())


def clean(rows: list[dict], seen: set[str]) -> tuple[list[dict], Counter]:
    """Drop empty rows and rows whose normalized text is already in `seen` (which is updated)."""
    kept, dropped = [], Counter()
    for row in rows:
        text = norm_text(row["text"])
        key = dedup_key(text)
        if not key:
            dropped["empty"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            kept.append({"text": text, "intent": row["intent"], "queue": INTENT_TO_QUEUE[row["intent"]]})
    return kept, dropped


def split_val(train: list[dict], per_class: int, rng: random.Random) -> tuple[list[dict], list[dict]]:
    by_intent = defaultdict(list)
    for row in train:
        by_intent[row["intent"]].append(row)
    new_train, val = [], []
    for intent in sorted(by_intent):
        rows = by_intent[intent]
        rng.shuffle(rows)
        val += rows[:per_class]
        new_train += rows[per_class:]
    rng.shuffle(new_train)
    rng.shuffle(val)
    return new_train, val


def sample_per_class(train: list[dict], k: int | None) -> list[dict]:
    """First k rows of each intent, in file order. Subsets are nested: k=2 is inside k=10."""
    if k is None:
        return list(train)
    counts, out = Counter(), []
    for row in train:
        if counts[row["intent"]] < k:
            counts[row["intent"]] += 1
            out.append(row)
    return out


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_raw(source: str) -> dict[str, list[dict]]:
    from datasets import load_dataset

    ds = load_dataset(source)
    out = {}
    for split in ("train", "test"):
        names = ds[split].features["label"].names
        out[split] = [
            {"text": r["text"], "intent": normalize_intent(names[r["label"]])} for r in ds[split]
        ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = random.Random(cfg["seed"])

    raw = load_raw(cfg["data"]["source"])
    unknown = {r["intent"] for rows in raw.values() for r in rows} - set(INTENT_TO_QUEUE)
    if unknown:
        raise SystemExit(f"Intents missing from taxonomy.py: {sorted(unknown)}")

    seen: set[str] = set()
    train, dropped_train = clean(raw["train"], seen)
    test, dropped_test = clean(raw["test"], seen)  # also drops test texts present in train
    train, val = split_val(train, cfg["data"]["val_per_class"], rng)
    rng.shuffle(test)

    out_dir = Path(cfg["data"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        write_jsonl(out_dir / f"{name}.jsonl", rows)

    per_class = Counter(r["intent"] for r in train)
    report = {
        "source": cfg["data"]["source"],
        "raw": {k: len(v) for k, v in raw.items()},
        "dropped_train": dict(dropped_train),
        "dropped_test": dict(dropped_test),
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "intents": len(per_class),
        "train_rows_per_intent": {"min": min(per_class.values()), "max": max(per_class.values())},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
