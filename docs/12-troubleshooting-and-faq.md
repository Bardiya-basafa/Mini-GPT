# 12 · Troubleshooting & FAQ

[← Previous](11-code-tour.md) · [Index](README.md) · [Glossary →](glossary.md)

---

## 12.1 Problems and fixes

| What you see | Why | Fix |
|---|---|---|
| `nvidia-smi: command not found` or "NVIDIA-SMI has failed" | no GPU attached | **Runtime → Change runtime type → T4 GPU**, then re-run from the top |
| "Cannot connect to GPU backend" / no T4 available | free GPUs are temporarily used up | try again later (often a few hours) |
| `fatal: repository ... not found` when cloning | wrong `REPO_URL`, or the repository is private | check the URL in cell 1.3. Make the repository public, or use a personal access token in the URL |
| `FileNotFoundError: .../train.bin not found` | data not prepared (or not restored in this session) | run the data cell (section 3) again. With a backup on Drive it takes ~1 minute |
| `ValueError: dataset ... has vocab_size=..., config says ...` | the data folder was built with another vocabulary size | prepare data with the same `--vocab_size` as the config's `data.vocab_size` |
| `ValueError: checkpoint ... was trained with a different model config` | you changed the architecture but kept the same `run_name` | give the new config a new `run_name` (or delete the old run folder on Drive) |
| `KeyError: unknown config key(s)` | a typo in a YAML file or `--set` | use the exact names from [`configs/main.yaml`](../configs/main.yaml) |
| `CUDA out of memory` | batch too big for the GPU (e.g. a larger custom model) | halve `train.batch_size` and double `train.grad_accum_steps` (same tokens per step) |
| loss is `nan` or shoots up | learning rate too high for your custom setting | lower `train.lr` (e.g. 6e-4) and keep `grad_clip: 1.0`. Start a new `run_name` |
| first eval loss is far from 8.3 | data/vocab mismatch or a code change broke initialisation | run `python -m pytest`; check the vocabulary size |
| `[train] already finished ... nothing to do` | this run already reached `max_steps` | that's success! Use a new `run_name` to train again, or raise `max_steps` to continue |
| Colab session disconnected | idle timeout or usage limit | re-run section 1 + the data cell, then the interrupted cell. Training resumes from the last checkpoint |
| data preparation is very slow | Colab's free CPUs are few (usually 2) | expected the first time (~20-30 min). Later sessions restore from Drive |
| `[judge] ANTHROPIC_API_KEY not set; skipping` | no key configured | expected if you don't use the judge. Otherwise add the Colab secret (chapter 10, step 8) |
| `61 passed` became failures after you edited code | your change broke something | read the first failure message. The test names say what's expected |

## 12.2 Frequently asked questions

**Do I need to understand all the math to use this?**
No. Chapter 10 lets you run everything without understanding it, and chapters 1-9 explain the
ideas in plain words first, math second.

**How long does everything take?**
Setup ~5 min, data ~25 min (first time), training ~1-2 h, evaluation ~5 min, ablations
~1.5-2.5 h (optional, can be split across days).

**Does it cost anything?**
No. Colab, Drive and GitHub are free. Only the optional AI judge uses a paid API.

**Can I close my browser during training?**
On the free tier, closing the tab or letting the computer sleep usually stops the session soon
after. It's safe, because training resumes from the last checkpoint, but you lose up to ~500
steps of progress each time. Keep the tab open to avoid that.

**Why are my results different from someone else's?**
GPU type and speed, random seeds and the exact data order differ slightly. Loss values should
still be close. Generated stories differ every time you sample (unless you use `--greedy` or a
fixed `--seed`).

**Will this model write anything other than children's stories?**
No. It only knows TinyStories. Ask it about physics and you'll get a story about a little girl
who likes physics, at best. That's expected and is exactly why TinyStories works for such a small
model.

**Why not just use a pretrained model from Hugging Face?**
The goal is learning: every component here is written by hand so you can see exactly how it
works. (Hugging Face is only used to *download* the dataset and, optionally, as a tokenizer
speed comparison.)

**What should I try next?**
Train with `pos_encoding: rope`, try a bigger model, change the prompts, or read the "Next steps"
list in the main [README](../README.md#limitations-and-next-steps): RMSNorm, SwiGLU, more seeds,
longer contexts.

**I want to show this project to employers or universities. What matters most?**
The README with your real results (run section 9 of the notebook), the ablation findings written
in your own words ("Observed: ..." lines in the README), and being able to explain every
component. These chapters give you exactly that.

---

[← Previous](11-code-tour.md) · [Index](README.md) · [Glossary →](glossary.md)
