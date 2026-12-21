"""LoRA fine-tuning with a plain PyTorch loop (GPU if there is one, else CPU).

The loss is computed on the answer tokens only: the prompt part of every sequence is
masked with -100. Only the adapter is saved.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from . import load_config
from .data import read_jsonl, sample_per_class
from .modeling import load_tokenizer, pick_device
from .prompts import ft_messages, target_json


def encode_example(tok, text: str, intent: str, max_len: int = 256) -> dict:
    messages = ft_messages(text)
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(
        messages + [{"role": "assistant", "content": target_json(intent)}], tokenize=False
    )
    if not full.startswith(prompt):
        raise ValueError("Chat template does not render the prompt as a prefix of the full text")
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def batches(examples: list[dict], size: int, pad_id: int, device="cpu"):
    for i in range(0, len(examples), size):
        yield {k: v.to(device) for k, v in collate(examples[i : i + size], pad_id).items()}


@torch.no_grad()
def mean_loss(model, examples: list[dict], size: int, pad_id: int) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in batches(examples, size, pad_id, next(model.parameters()).device):
        n = int((batch["labels"] != -100).sum())
        total += float(model(**batch).loss) * n
        count += n
    model.train()
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--per-class", type=int, default=None, help="training rows per intent (default: all)")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (for timing runs)")
    parser.add_argument("--out", required=True, help="directory for the adapter")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tc, lc = cfg["train"], cfg["lora"]
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(tc["threads"])
    rng = random.Random(cfg["seed"])

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    tok = load_tokenizer(cfg["model"]["base"])
    data_dir = Path(cfg["data"]["dir"])
    train_rows = sample_per_class(read_jsonl(data_dir / "train.jsonl"), args.per_class)
    val_rows = read_jsonl(data_dir / "val.jsonl")
    train = [encode_example(tok, r["text"], r["intent"]) for r in train_rows]
    val = [encode_example(tok, r["text"], r["intent"]) for r in val_rows]

    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["base"]).float()
    model = get_peft_model(
        model,
        LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"], task_type="CAUSAL_LM",
        ),
    )
    device = pick_device()
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(train) / tc["batch_size"])
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * tc["warmup_ratio"]))

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=tc["learning_rate"], weight_decay=tc["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    print(f"{len(train)} train rows, {total_steps} steps, {trainable:,} trainable of {total_params:,} params", flush=True)

    model.train()
    step, start, window = 0, time.time(), []
    while step < total_steps:
        rng.shuffle(train)
        for batch in batches(train, tc["batch_size"], tok.pad_token_id, device):
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            window.append(loss.item())
            if step % 10 == 0 or step == total_steps:
                record = {
                    "step": step, "train_loss": round(sum(window) / len(window), 4),
                    "lr": scheduler.get_last_lr()[0], "elapsed_s": round(time.time() - start, 1),
                }
                window = []
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                print(record, flush=True)
            if step >= total_steps:
                break

    train_seconds = time.time() - start
    val_loss = mean_loss(model, val, tc["batch_size"], tok.pad_token_id)
    model.save_pretrained(out_dir)
    summary = {
        "base_model": cfg["model"]["base"], "per_class": args.per_class, "train_rows": len(train),
        "epochs": args.epochs, "steps": step, "batch_size": tc["batch_size"],
        "learning_rate": tc["learning_rate"], "lora": lc,
        "trainable_params": trainable, "total_params": total_params,
        "val_loss": round(val_loss, 4), "train_minutes": round(train_seconds / 60, 1),
        "seconds_per_step": round(train_seconds / max(step, 1), 2),
        "device": str(device),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
