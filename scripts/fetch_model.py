"""Download the base model into the Hugging Face cache, resuming until it is complete.

Useful on an unreliable connection: run this once, then set HF_HUB_OFFLINE=1 for the
other commands so they never wait on the network.
"""

import sys
import time

from huggingface_hub import snapshot_download

from ticket_router import load_config

FILES = ["config.json", "generation_config.json", "tokenizer*", "vocab.json", "merges.txt", "*.safetensors"]


def main() -> None:
    base = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml")["model"]["base"]
    for attempt in range(1, 61):
        try:
            path = snapshot_download(base, allow_patterns=FILES)
            print(f"done after {attempt} attempt(s): {path}", flush=True)
            return
        except Exception as exc:  # network errors come in many types; retry them all
            print(f"attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            time.sleep(30)
    raise SystemExit("model download did not complete")


if __name__ == "__main__":
    main()
