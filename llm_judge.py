"""Optional: grade generated stories with an LLM, as in the TinyStories paper.

Eldan & Li (2023) evaluated small models by giving GPT-4 a story beginning
plus the model's completion and asking it to grade the completion like a
teacher grading a student. This script does the same with Claude, scoring
**grammar**, **coherence** (consistency with the beginning and within the
story) and **creativity** from 1 to 10.

Usage::

    export ANTHROPIC_API_KEY=...        # on Colab: set it as a notebook secret
    python llm_judge.py --samples results/main/samples.jsonl

If no API key is set (or the ``anthropic`` package isn't installed), the
script prints a message and exits successfully, so it can always run in the
notebook.

Outputs next to the samples: ``judge_scores.jsonl`` (one grade per story)
and ``judge_summary.{json,md}`` (mean scores per decoding setting).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You are a strict but fair primary-school teacher grading short stories.
A student was given the beginning of a story and asked to complete it. The text before the
marker *** was written by the teacher; the text after *** was written by the student.
The student's language is meant to be simple, suitable for a 3-4 year old reader;
do not penalise simple vocabulary. Judge only the student's part (but judge coherence
relative to the beginning). If the completion is cut off mid-sentence, ignore the cut-off itself.

Score each criterion as an integer from 1 (very poor) to 10 (excellent):
- grammar: spelling, punctuation, grammatical correctness.
- coherence: does the completion follow logically from the beginning, keep characters
  and facts consistent, and make sense as a story?
- creativity: is the plot interesting, original, and engaging for a child?
Give a one-sentence justification first, then the scores."""

SCHEMA = {
    "type": "object",
    "properties": {
        "justification": {"type": "string"},
        "grammar": {"type": "integer"},
        "coherence": {"type": "integer"},
        "creativity": {"type": "integer"},
    },
    "required": ["justification", "grammar", "coherence", "creativity"],
    "additionalProperties": False,
}

CRITERIA = ("grammar", "coherence", "creativity")


def has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def grade(client, model: str, effort: str, prompt: str, completion: str) -> dict | None:
    """Ask the judge for one grade. Returns None if the request was declined."""
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"{prompt}***{completion}"}],
        # Structured output: the response is guaranteed to be JSON matching SCHEMA.
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        # Server-side fallback: if the judge model declines a request, the API
        # retries it on a suitable fallback model within the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return None
    text = next(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    for c in CRITERIA:
        data[c] = max(1, min(10, int(data[c])))  # schema can't express ranges; clamp
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", required=True, help="samples.jsonl written by evaluate.py")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--settings", default=None, help="Comma-separated decoding settings to grade (default: all)")
    args = p.parse_args()

    if not has_credentials():
        print("[judge] ANTHROPIC_API_KEY not set; skipping LLM-as-judge evaluation.")
        return
    try:
        import anthropic
    except ImportError:
        print("[judge] `anthropic` not installed (pip install anthropic); skipping.")
        return

    samples_path = Path(args.samples)
    rows = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.settings:
        keep = set(args.settings.split(","))
        rows = [r for r in rows if r["setting"] in keep]

    client = anthropic.Anthropic()
    out_rows = []
    for i, r in enumerate(rows):
        try:
            g = grade(client, args.model, args.effort, r["prompt"], r["completion"])
        except anthropic.AuthenticationError:
            sys.exit("[judge] authentication failed: check ANTHROPIC_API_KEY")
        except anthropic.RateLimitError:
            print("[judge] rate limited even after the SDK's retries; stopping early with partial results")
            break
        except anthropic.APIStatusError as e:
            print(f"[judge] API error {e.status_code} on sample {i}: {e.message}; skipping it")
            continue
        except anthropic.APIConnectionError:
            print(f"[judge] network error on sample {i}; skipping it")
            continue
        if g is None:
            print(f"[judge] sample {i} was declined by the judge; skipping it")
            continue
        out_rows.append({**r, **g})
        print(f"[judge] {i + 1}/{len(rows)} {r['setting']:>16} | "
              + " ".join(f"{c}={g[c]}" for c in CRITERIA))

    if not out_rows:
        print("[judge] no grades collected")
        return

    out_dir = samples_path.parent
    with open(out_dir / "judge_scores.jsonl", "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {}
    for setting in dict.fromkeys(r["setting"] for r in out_rows):
        sub = [r for r in out_rows if r["setting"] == setting]
        summary[setting] = {c: round(statistics.mean(r[c] for r in sub), 2) for c in CRITERIA}
        summary[setting]["n"] = len(sub)
    (out_dir / "judge_summary.json").write_text(json.dumps({"judge_model": args.model, "scores": summary}, indent=2))
    md = [f"Judge: `{args.model}` (scores 1-10, mean over prompts)", "",
          "| Decoding | Grammar | Coherence | Creativity | n |", "|---|---|---|---|---|"]
    for s, v in summary.items():
        md.append(f"| `{s}` | {v['grammar']} | {v['coherence']} | {v['creativity']} | {v['n']} |")
    (out_dir / "judge_summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
