"""Route tickets from the command line with a trained adapter.

    router-predict --adapter outputs/k30 "My card still hasn't arrived"
"""

import argparse
import json

from . import load_config
from .modeling import Generator, load_model, load_tokenizer, render
from .prompts import ft_messages, parse_output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("tickets", nargs="*", help="ticket texts; omit to type them interactively")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tok = load_tokenizer(cfg["model"]["base"])
    gen = Generator(load_model(cfg["model"]["base"], args.adapter), tok, cfg["model"]["max_new_tokens"])

    def route(text: str) -> None:
        raw, _ = gen.generate(render(tok, ft_messages(text)))
        parsed = parse_output(raw)
        print(json.dumps({"queue": parsed["queue"], "intent": parsed["intent"]}) if parsed["valid_json"] else f"unparseable: {raw!r}")

    if args.tickets:
        for text in args.tickets:
            route(text)
        return
    while True:
        try:
            text = input("ticket> ").strip()
        except EOFError:
            break
        if not text:
            break
        route(text)


if __name__ == "__main__":
    main()
