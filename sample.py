"""Generate stories from a trained model.

Usage::

    python sample.py --config configs/main.yaml --prompt "Once upon a time" --temperature 0.8 --top_k 50
    python sample.py --run_dir /path/to/run --greedy
    python sample.py --config configs/main.yaml --num_samples 3 --top_p 0.9 --no_kv_cache

Without ``--prompt``, generation starts from ``<|endoftext|>`` alone, i.e.
the model writes a story from scratch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model.generate import generate
from utils.checkpoint import load_model_for_inference
from utils.config import load_config


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    greedy: bool = False,
    use_kv_cache: bool = True,
    num_samples: int = 1,
    seed: int | None = None,
) -> list[str]:
    """Prompt string in, list of generated continuations (strings) out.

    The prompt is prefixed with ``<|endoftext|>``, because in training every
    story starts right after that token. Generation stops at the next
    ``<|endoftext|>`` (end of story).
    """
    device = next(model.parameters()).device
    eot = tokenizer.eot_token_id
    ids = [eot] + tokenizer.encode(prompt, allowed_special="none")
    idx = torch.tensor([ids] * num_samples, dtype=torch.long, device=device)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
    out = generate(model, idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                   greedy=greedy, use_kv_cache=use_kv_cache, eos_token_id=eot, generator=gen)
    texts = []
    for row in out.tolist():
        new = row[len(ids):]
        if eot in new:
            new = new[: new.index(eot)]
        texts.append(tokenizer.decode(new))
    return texts


def resolve_run_dir(args) -> Path:
    if args.run_dir:
        return Path(args.run_dir)
    if args.config:
        return load_config(args.config, args.set).run_dir
    raise SystemExit("pass --config or --run_dir")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="Config of the run to sample from")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--run_dir", help="Alternatively, the run directory itself")
    p.add_argument("--prompt", default="")
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--no_kv_cache", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    model, tok, cfg, meta = load_model_for_inference(resolve_run_dir(args), args.device)
    print(f"[sample] {cfg.run_name}: step {meta['step']:,}, {model.num_params()['total']:,} params")
    texts = generate_text(model, tok, args.prompt, args.max_new_tokens, args.temperature, args.top_k,
                          args.top_p, args.greedy, not args.no_kv_cache, args.num_samples, args.seed)
    for i, t in enumerate(texts):
        print(f"\n===== sample {i + 1} =====")
        print(args.prompt + t)


if __name__ == "__main__":
    main()
