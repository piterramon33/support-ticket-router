# Support Ticket Router: fine-tuning vs prompting

[![CI](https://github.com/piterramon33/support-ticket-router/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/support-ticket-router/actions/workflows/ci.yml)

A small open-source LLM is fine-tuned with LoRA to route banking support tickets, and
measured against the three things you would try first: a prompt, a better prompt, and a
classical classifier.

```
"I topped up an hour ago and the money still isn't there"
→ {"queue": "top_ups", "intent": "pending_top_up"}
```

The question this repo answers is not "can a model be fine-tuned" but **"when is
fine-tuning worth it over prompting, and how much labelled data does it take?"**

**Stack:** Python, PyTorch, Hugging Face Transformers, PEFT (LoRA), scikit-learn.

| | |
|---|---|
| Task | 77 customer intents → one of 8 support queues + the intent, as JSON |
| Dataset | [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77), 13k real customer messages, CC-BY-4.0 |
| Base model | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0, ungated |
| LoRA | `r=16`, `alpha=32`, dropout 0.05, attention + MLP projections |

## What is compared

All LLM methods use the same base model, the same test rows and the same greedy decoding.

| Method | Labelled data it uses | What goes in the prompt |
|---|---|---|
| `zero_shot` | none | Instructions + all 77 intents grouped by queue |
| `few_shot` | 77 tickets | The above + one worked example per intent |
| `retrieval` | 2,310 tickets, or all | The above + the 8 most similar labelled tickets (TF-IDF) |
| `finetuned` | 154 / 770 / 2,310 / all | One sentence. No intent list: the taxonomy is in the adapter |
| `tfidf_logreg` | 154 / 770 / 2,310 / all | (no LLM) TF-IDF + logistic regression |

The retrieval prompt and the classical baseline are there on purpose. They are the two
honest objections to fine-tuning an LLM for this: "a good prompt would do" and "you
don't need an LLM at all". Each fine-tune is compared with them at the same amount of
labelled data.

## Results

**The LLM runs have not been executed yet.** They need a GPU; see
[Run it](#run-it). This section will be filled in with the numbers from that run and
nothing else.

What has been measured so far, on a laptop CPU, is the classical baseline (first 500
rows of the shuffled test file):

| TF-IDF + logistic regression | Training rows | Intent accuracy |
|---|---|---|
| 2 tickets per intent | 154 | 37.0% |
| 10 per intent | 770 | 65.8% |
| 30 per intent | 2,310 | 81.0% |
| all | 9,610 | 89.0% |

That is the bar: a fine-tuned LLM that does not beat these at the same data budget has
not earned its cost.

## Run it

### Colab (GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/piterramon33/support-ticket-router/blob/main/notebooks/train_on_colab.ipynb)

[notebooks/train_on_colab.ipynb](notebooks/train_on_colab.ipynb) runs everything on a
free T4: data, baselines, the three prompted runs, four fine-tunes, the results table
and the data-efficiency plot.

### Command line

```bash
git clone https://github.com/piterramon33/support-ticket-router
cd support-ticket-router
pip install -e .

router-data                                   # download, clean, split
router-baseline                               # TF-IDF + logistic regression
router-eval --method zero_shot
router-eval --method few_shot
router-eval --method retrieval --pool-per-class 30 --name retrieval_k30
router-train --per-class 30 --epochs 3 --out outputs/k30
router-eval --method finetuned --adapter outputs/k30 --name finetuned_k30
router-report                                 # results/results.md + plot
router-predict --adapter outputs/k30 "Someone stole my phone, what do I do?"
```

Every command takes `--config` (default [configs/default.yaml](configs/default.yaml)).

### No GPU

[configs/smoke.yaml](configs/smoke.yaml) swaps in a 135M model and 10 test rows to
check that the code runs. Its numbers say nothing about quality. Training the real
model on CPU is not practical: on the laptop this was developed on, the 135M model
alone took 26 seconds per optimizer step.

```bash
pip install -e ".[dev]" && pytest
router-train --config configs/smoke.yaml --per-class 2 --epochs 1 --max-steps 6 --out outputs/smoke
router-eval --config configs/smoke.yaml --method finetuned --adapter outputs/smoke --out-dir outputs/smoke_results
```

## How it works

| Code | What it does |
|---|---|
| [taxonomy.py](src/ticket_router/taxonomy.py) | The 8 queues and which of the 77 intents each one owns. |
| [data.py](src/ticket_router/data.py) | Downloads Banking77, normalizes and deduplicates, removes test texts that also appear in train, carves out a validation split, writes shuffled JSONL plus a `report.json`. |
| [prompts.py](src/ticket_router/prompts.py) | The prompt for each method, the JSON target, and the output parser. |
| [train.py](src/ticket_router/train.py) | LoRA training in a plain PyTorch loop. Loss on the answer tokens only. Saves the adapter and a `train_summary.json`. |
| [modeling.py](src/ticket_router/modeling.py) | Model loading and a greedy decoder that caches the shared prompt prefix. |
| [evaluate.py](src/ticket_router/evaluate.py) | Runs one method over the test rows and writes metrics and predictions. |
| [baseline.py](src/ticket_router/baseline.py) | TF-IDF + logistic regression on the same subsets and rows. |
| [report.py](src/ticket_router/report.py) | Results table and data-efficiency plot. |

## Design notes

- **Structured output, strictly scored.** The model must emit
  `{"queue": ..., "intent": ...}`. Output that does not parse, or names an intent that
  is not in the taxonomy, counts as wrong. `valid_json` is reported separately.
- **The queue is derived, not annotated.** Banking77 labels only the intent. The 8
  queues are my own grouping in [taxonomy.py](src/ticket_router/taxonomy.py), so the
  queue is a deterministic function of the intent. Intent accuracy is the headline
  metric; queue accuracy shows whether errors at least land with the right team.
- **Leak control.** Banking77 ships an official train/test split. On top of it, texts
  are deduplicated after normalization (8 train and 9 test rows dropped), including
  test texts that already appear in train. Validation rows come out of train.
- **Nested training subsets.** The 2-per-intent set is inside the 10-per-intent set,
  which is inside the 30-per-intent set, so the data-efficiency curve changes only the
  amount of data.
- **Same information budget.** `retrieval_k30` retrieves from exactly the 2,310 tickets
  that `finetuned_k30` and `tfidf_logreg_30` train on.
- **Loss masking.** Prompts are rendered with the model's chat template and masked with
  `-100`; only the JSON answer contributes to the loss.
- **Prompt-prefix caching.** The long system prompt of the prompted methods is run
  through the model once and its key/value cache is reused, so their reported seconds
  per ticket are not inflated by re-reading 77 intents each time.
- **Confidence intervals.** Accuracy is reported with a 95% Wilson interval, because a
  few hundred test rows cannot separate methods that are two points apart.

## Limits

- One dataset, one base model, one seed per configuration.
- English only, and a single domain (retail banking).
- Banking77 has known label noise between near-duplicate intents, which caps the
  accuracy any method can reach.
- No hyperparameter search: rank, learning rate and epochs were set once.

## License

MIT for the code. Banking77 is CC-BY-4.0 (Casanueva et al., 2020,
[arXiv:2003.04807](https://arxiv.org/abs/2003.04807)); the base model is Apache-2.0.
