"""Model loading and greedy decoding (with an optional cached prompt prefix)."""

import copy

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer(base: str):
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(base: str, adapter: str | None = None):
    """Base model in float32 on GPU if there is one. With an adapter, LoRA is merged in memory (nothing is saved)."""
    model = AutoModelForCausalLM.from_pretrained(base).float()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.to(pick_device()).eval()


def render(tok, messages: list[dict]) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class Generator:
    """Greedy decoder that stops at the first '}' or end-of-turn token.

    `set_prefix` runs a shared prompt prefix (for example a long system prompt) through
    the model once and reuses its key/value cache for every later prompt.
    """

    def __init__(self, model, tok, max_new_tokens: int = 40):
        self.model, self.tok, self.max_new_tokens = model, tok, max_new_tokens
        self.device = next(model.parameters()).device
        self.stop_ids = {tok.eos_token_id}
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end != tok.unk_token_id:
            self.stop_ids.add(im_end)
        self.prefix_ids: list[int] = []
        self.prefix_cache = None

    def encode(self, prompt: str) -> list[int]:
        return self.tok(prompt, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def set_prefix(self, prompt_a: str, prompt_b: str) -> int:
        """Cache the longest token prefix shared by two prompts. Returns its length."""
        a, b = self.encode(prompt_a), self.encode(prompt_b)
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        n = max(n - 1, 0)  # keep at least one fresh token per prompt
        if n == 0:
            return 0
        self.prefix_ids = a[:n]
        out = self.model(input_ids=torch.tensor([self.prefix_ids], device=self.device), use_cache=True)
        self.prefix_cache = out.past_key_values
        return n

    @torch.no_grad()
    def generate(self, prompt: str) -> tuple[str, int]:
        """Returns (generated text, number of prompt tokens)."""
        ids = self.encode(prompt)
        n = len(self.prefix_ids)
        if self.prefix_cache is not None and ids[:n] == self.prefix_ids:
            cache, step_input = copy.deepcopy(self.prefix_cache), ids[n:]
        else:
            cache, step_input = None, ids
        generated: list[int] = []
        for _ in range(self.max_new_tokens):
            out = self.model(input_ids=torch.tensor([step_input], device=self.device), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            token = int(out.logits[0, -1].argmax())
            if token in self.stop_ids:
                break
            generated.append(token)
            if "}" in self.tok.decode([token]):
                break
            step_input = [token]
        return self.tok.decode(generated, skip_special_tokens=True), len(ids)
