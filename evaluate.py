"""Evaluate a trained run: validation loss / perplexity / bits-per-byte, samples, KV-cache speed.

Usage::

    python evaluate.py --config configs/main.yaml
    python evaluate.py --config configs/ablations/pos_rope.yaml --skip_generations --skip_kv_benchmark

Writes to ``$MINIGPT_RESULTS/<run_name>/`` (or ``--out_dir``):

    metrics.json            val loss, perplexity, bits per byte, params, training time
    loss_curve.png          train/val curves
    samples.jsonl / .md     10 fixed prompts x several decoding settings
    kv_cache_benchmark.json speed with/without the KV cache + output equality check

Three metrics, and why bits per byte (BPB):
    loss  = mean cross-entropy per *token* (nats)
    ppl   = exp(loss), the effective number of equally likely next tokens
    bpb   = total bits / total bytes of text = loss / ln 2 x (tokens / bytes)

Loss and perplexity are per token, so they depend on the tokenizer: a
bigger vocabulary has fewer, "harder" tokens per story, which raises
per-token loss even when the model is better. BPB normalises by the
underlying text and is comparable across vocabulary sizes (the
vocabulary ablation relies on it).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml

from data.dataset import TokenDataset
from model.generate import benchmark_kv_cache
from sample import generate_text
from utils.checkpoint import load_model_for_inference
from utils.config import load_config
from utils.paths import REPO_ROOT, results_root
from utils.plotting import plot_run_curves


@torch.no_grad()
def full_validation(model, val_ds: TokenDataset, block_size: int, batch_size: int, device,
                    use_fp16: bool, max_tokens: int | None = None) -> dict:
    """Exact loss over the validation split in non-overlapping windows.

    Each window starts with no context, so its first few tokens are harder to
    predict than in a sliding-window evaluation. This makes the number
    slightly pessimistic, but it's cheap and identical for every model we
    compare.
    """
    ctx = torch.autocast("cuda", dtype=torch.float16) if (use_fp16 and device.type == "cuda") else nullcontext()
    total_nats = 0.0
    total_targets = 0
    t0 = time.time()
    for x, y in val_ds.iter_sequential(block_size, batch_size, max_tokens):
        x, y = x.to(device), y.to(device)
        with ctx:
            _, loss = model(x, y)
        total_nats += loss.item() * y.numel()
        total_targets += y.numel()
    loss = total_nats / total_targets

    split_meta = val_ds.meta.get("splits", {}).get("val", {})
    if split_meta.get("n_bytes"):
        bytes_per_token = split_meta["n_bytes"] / split_meta["n_tokens"]
        bpb = loss / math.log(2) / bytes_per_token
    else:
        bytes_per_token, bpb = None, None
    return {
        "val_loss": loss,
        "val_perplexity": math.exp(loss),
        "val_bits_per_byte": bpb,
        "bytes_per_token": bytes_per_token,
        "n_eval_tokens": total_targets,
        "eval_seconds": time.time() - t0,
    }


def run_generations(model, tokenizer, prompts_cfg: dict, out_dir: Path) -> list[dict]:
    """Generate one completion per (prompt, decoding setting); save as JSONL and Markdown."""
    rows = []
    max_new = prompts_cfg.get("max_new_tokens", 200)
    seed = prompts_cfg.get("seed", 42)
    for setting, params in prompts_cfg["decoding"].items():
        for pi, prompt in enumerate(prompts_cfg["prompts"]):
            completion = generate_text(model, tokenizer, prompt, max_new_tokens=max_new,
                                       seed=seed + pi, **params)[0]
            rows.append({"prompt_id": pi, "prompt": prompt, "setting": setting,
                         "params": params, "completion": completion})
    with open(out_dir / "samples.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = ["# Sample generations", ""]
    for setting, params in prompts_cfg["decoding"].items():
        lines += [f"## `{setting}`  {json.dumps(params)}", ""]
        for r in rows:
            if r["setting"] == setting:
                lines += [f"**{r['prompt_id'] + 1}.** **{r['prompt']}**{r['completion']}", ""]
    (out_dir / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="Config of the run to evaluate")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--run_dir", help="Alternatively, the run directory")
    p.add_argument("--out_dir", help="Default: $MINIGPT_RESULTS/<run_name>")
    p.add_argument("--prompts", default=str(REPO_ROOT / "configs" / "eval_prompts.yaml"))
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_val_tokens", type=int, default=None, help="Cap evaluated tokens (quick checks)")
    p.add_argument("--skip_generations", action="store_true")
    p.add_argument("--skip_kv_benchmark", action="store_true")
    p.add_argument("--kv_bench_repeats", type=int, default=3)
    p.add_argument("--kv_bench_batch_sizes", default="1,8")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif args.config:
        run_dir = load_config(args.config, args.set).run_dir
    else:
        raise SystemExit("pass --config or --run_dir")

    device = torch.device(args.device)
    model, tok, cfg, meta = load_model_for_inference(run_dir, device)
    out_dir = Path(args.out_dir) if args.out_dir else results_root() / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[eval] {cfg.run_name} @ step {meta['step']:,} -> {out_dir}")

    # 1. Validation metrics ------------------------------------------------
    val_ds = TokenDataset(cfg.data_dir, "val")
    metrics = full_validation(model, val_ds, cfg.model.block_size, args.batch_size, device,
                              use_fp16=True, max_tokens=args.max_val_tokens)
    summary_path = run_dir / "summary.json"
    run_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    metrics.update({
        "run_name": cfg.run_name,
        "step": meta["step"],
        "tokens_seen": meta["tokens_seen"],
        "train_time_s": meta.get("train_time"),
        "median_tokens_per_sec": run_summary.get("median_tokens_per_sec"),
        "peak_gpu_mem_mb": run_summary.get("peak_gpu_mem_mb"),
        "num_params": model.num_params(),
        "vocab_size": cfg.data.vocab_size,
        "model": cfg.to_dict()["model"],
    })
    bpb = metrics["val_bits_per_byte"]
    print(f"[eval] val loss {metrics['val_loss']:.4f} | ppl {metrics['val_perplexity']:.2f} | "
          f"bpb {'n/a' if bpb is None else f'{bpb:.4f}'}")

    plot_run_curves(run_dir, out_dir / "loss_curve.png", title=f"{cfg.run_name}: training curves")

    # 2. Generations -------------------------------------------------------
    if not args.skip_generations:
        prompts_cfg = yaml.safe_load(Path(args.prompts).read_text())
        rows = run_generations(model, tok, prompts_cfg, out_dir)
        print(f"[eval] wrote {len(rows)} generations to {out_dir / 'samples.md'}")
        greedy = [r for r in rows if r["setting"] == "greedy"][:2]
        for r in greedy:
            print(f"\n>>> {r['prompt']}{r['completion']}\n")

    # 3. KV-cache benchmark -------------------------------------------------
    if not args.skip_kv_benchmark:
        # fp32 (no autocast): with half precision, tiny rounding differences
        # between the two code paths could flip a near-tie argmax, and we
        # want the equality check to test the algorithm, not fp16 noise.
        # Batch 1 is the latency-bound chat-style case; a larger batch shows
        # the compute savings once the GPU is actually busy.
        n_new = cfg.model.block_size - 1  # fill the whole context, no cache rebuild
        benches = []
        for bs in (int(b) for b in args.kv_bench_batch_sizes.split(",")):
            prompt = torch.full((bs, 1), tok.eot_token_id, dtype=torch.long, device=device)
            bench = benchmark_kv_cache(model, prompt, n_new, n_repeats=args.kv_bench_repeats)
            bench["device"] = str(device)
            if device.type == "cuda":
                bench["gpu"] = torch.cuda.get_device_name(device)
            benches.append(bench)
            print(f"[eval] KV cache, batch {bs}: {bench['without_cache']['tokens_per_sec']:.0f} -> "
                  f"{bench['with_cache']['tokens_per_sec']:.0f} tok/s ({bench['speedup']:.2f}x), "
                  f"identical greedy outputs: {bench['identical_outputs']}")
        (out_dir / "kv_cache_benchmark.json").write_text(json.dumps(benches, indent=2))
        metrics["kv_cache_speedup"] = {str(b["batch_size"]): b["speedup"] for b in benches}

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[eval] metrics -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
