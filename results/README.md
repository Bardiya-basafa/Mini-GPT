# Results

Filled in by running the pipeline (see `notebooks/run_on_colab.ipynb`, section 9):

| Path | Produced by |
|---|---|
| `tokenizer_comparison.{md,json}` | `python -m bpe.compare_hf` |
| `main/metrics.json` | `python evaluate.py --config configs/main.yaml` |
| `main/loss_curve.png` | `evaluate.py` |
| `main/samples.{md,jsonl}` | `evaluate.py` (10 prompts x 4 decoding settings) |
| `main/kv_cache_benchmark.json` | `evaluate.py` |
| `main/judge_summary.{md,json}` | `python llm_judge.py` (optional) |
| `ablations/{model_size,vocab_size,pos_encoding,weight_tying}.png` | `python run_ablations.py` |
| `ablations/summary.{md,csv,json}` | `run_ablations.py` |

After copying results here, run `python -m utils.update_readme` to fill the README tables.
