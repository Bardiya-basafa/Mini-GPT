"""Fill the results sections of README.md from the files in ``results/``.

Usage (after copying your Colab results into the repo's ``results/`` folder)::

    python -m utils.update_readme

Each section of the README sits between markers like
``<!-- BEGIN:main_results -->`` and ``<!-- END:main_results -->``. A section
is replaced only if its source file exists, so it's safe to run at any time.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from utils.paths import REPO_ROOT


def _fmt_time(seconds) -> str:
    if not seconds:
        return "–"
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h {rem // 60:02d}m" if h else f"{rem // 60}m {rem % 60:02d}s"


def main_results(res: Path) -> str | None:
    p = res / "main" / "metrics.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    n = m["num_params"]
    arch = m["model"]
    tps = m.get("median_tokens_per_sec")
    rows = [
        "| Model | Params (total / non-emb.) | Train tokens | Train time (T4) | Throughput | Val loss | Val PPL | Val BPB |",
        "|---|---|---|---|---|---|---|---|",
        f"| {m['run_name']} ({arch['n_layer']}L/{arch['n_head']}H/{arch['n_embd']}d, V={m['vocab_size']}) | {n['total'] / 1e6:.2f}M / {n['non_embedding'] / 1e6:.2f}M | "
        f"{m['tokens_seen'] / 1e6:.0f}M | {_fmt_time(m.get('train_time_s'))} | "
        f"{'–' if not tps else f'{tps / 1e3:.0f}k tok/s'} | {m['val_loss']:.4f} | {m['val_perplexity']:.2f} | "
        f"{m['val_bits_per_byte']:.4f} |",
    ]
    return "\n".join(rows)


def kv_cache(res: Path) -> str | None:
    p = res / "main" / "kv_cache_benchmark.json"
    if not p.exists():
        return None
    benches = json.loads(p.read_text())
    if isinstance(benches, dict):
        benches = [benches]
    rows = ["| Batch | Without cache | With cache | Speedup | Identical greedy output |", "|---|---|---|---|---|"]
    for b in benches:
        rows.append(f"| {b['batch_size']} | {b['without_cache']['tokens_per_sec']:.0f} tok/s | "
                    f"{b['with_cache']['tokens_per_sec']:.0f} tok/s | **{b['speedup']:.1f}x** | "
                    f"{'yes' if b['identical_outputs'] else 'no'} |")
    dev = benches[0].get("gpu", benches[0].get("device", ""))
    rows.append("")
    rows.append(f"Greedy generation of {benches[0]['n_new_tokens']} tokens (full context) on {dev}, fp32, "
                "best of several timed runs.")
    return "\n".join(rows)


def samples(res: Path, setting: str = "temp0.7_topk50", n: int = 3) -> str | None:
    p = res / "main" / "samples.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["setting"] == setting][:n]
    out = [f"Decoding: `{setting}` (more in [`results/main/samples.md`](results/main/samples.md)). "
           "**Bold** = prompt."]
    for r in rows:
        out += ["", f"> **{r['prompt']}**{r['completion']}".replace("\n", "\n> ")]
    return "\n".join(out)


def file_section(path: Path) -> str | None:
    return path.read_text().strip() if path.exists() else None


def replace_section(text: str, name: str, content: str) -> str:
    pattern = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(\n<!-- END:{name} -->)", re.S)
    if not pattern.search(text):
        print(f"[readme] marker {name} not found")
        return text
    return pattern.sub(lambda m: m.group(1) + content + m.group(2), text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--readme", default=str(REPO_ROOT / "README.md"))
    args = p.parse_args()
    res = Path(args.results_dir)
    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    sections = {
        "main_results": main_results(res),
        "tokenizer": file_section(res / "tokenizer_comparison.md"),
        "kv_cache": kv_cache(res),
        "ablations": file_section(res / "ablations" / "summary.md"),
        "samples": samples(res),
        "judge": file_section(res / "main" / "judge_summary.md"),
    }
    for name, content in sections.items():
        if content is None:
            print(f"[readme] {name}: no results yet, leaving placeholder")
            continue
        text = replace_section(text, name, content)
        print(f"[readme] {name}: updated")
    readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
