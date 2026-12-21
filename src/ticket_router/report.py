"""Collect results/*.json into results/results.md and a data-efficiency plot."""

import argparse
import json
from pathlib import Path


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="results")
    args = parser.parse_args()
    out_dir = Path(args.dir)
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("*.json"))]
    results.sort(key=lambda r: r["intent_accuracy"])

    lines = [
        "| Run | Labelled rows used | Intent accuracy (95% CI) | Queue accuracy | Valid JSON | Prompt tokens | s / ticket |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lo, hi = r["intent_accuracy_ci95"]
        rows = r.get("train", {}).get("train_rows") or r.get("train_rows")
        if rows is None:
            rows = {"zero_shot": 0, "few_shot": 77}.get(r["method"], "?")
            if r["method"] == "retrieval":
                rows = f"{77 * r['pool_per_class']} (pool)" if r.get("pool_per_class") else "all (pool)"
        lines.append(
            f"| {r['name']} | {rows} | {pct(r['intent_accuracy'])} ({pct(lo)}-{pct(hi)}) | "
            f"{pct(r['queue_accuracy'])} | {pct(r['valid_json'])} | "
            f"{r.get('mean_prompt_tokens', '-')} | {r.get('seconds_per_ticket', '-')} |"
        )
    n = {r["n"] for r in results}
    table = "\n".join(lines) + f"\n\nTest rows per run: {sorted(n)}\n"
    (out_dir / "results.md").write_text(table, encoding="utf-8")
    print(table)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    series = {
        "LoRA fine-tune": [(r["train"]["train_rows"], r) for r in results if r["method"] == "finetuned" and "train" in r],
        "TF-IDF + logistic regression": [(r["train_rows"], r) for r in results if r["method"] == "tfidf_logreg"],
        "Retrieval few-shot prompt": [
            (77 * r["pool_per_class"], r) for r in results if r["method"] == "retrieval" and r.get("pool_per_class")
        ],
    }
    for (label, points), colour in zip(series.items(), ("#1f6feb", "#8b949e", "#d29922")):
        points.sort(key=lambda p: p[0])
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [100 * p[1]["intent_accuracy"] for p in points]
        err = [
            [y - 100 * p[1]["intent_accuracy_ci95"][0] for y, p in zip(ys, points)],
            [100 * p[1]["intent_accuracy_ci95"][1] - y for y, p in zip(ys, points)],
        ]
        ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3, label=label, color=colour)
    for r in results:
        if r["method"] in ("zero_shot", "few_shot"):
            ax.axhline(100 * r["intent_accuracy"], linestyle="--", linewidth=1, color="#cf222e" if r["method"] == "zero_shot" else "#8250df", label=f"{r['method']} prompt")
    ax.set_xscale("log")
    ax.set_xlabel("Labelled training rows (log scale)")
    ax.set_ylabel("Intent accuracy on test rows (%)")
    ax.set_title("Banking77 ticket routing, Qwen2.5-0.5B")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "data_efficiency.png", dpi=150)
    print(f"wrote {out_dir / 'data_efficiency.png'}")


if __name__ == "__main__":
    main()
