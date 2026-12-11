# 10 · Step-by-step Colab guide

> **In one sentence:** put the code on GitHub, open the notebook in Google Colab, switch on the
> free GPU, and run the cells from top to bottom. This chapter walks through every click and
> tells you what you should see.

[← Previous](09-evaluation-and-experiments.md) · [Index](README.md) · [Next: Code tour →](11-code-tour.md)

---

## The route

```mermaid
flowchart LR
    A["1 · Code on GitHub"] --> B["2 · Open notebook<br/>in Colab"]
    B --> C["3 · Turn on GPU"]
    C --> D["4 · Run setup cells"]
    D --> E["5 · Data (~25 min)"]
    E --> F["6 · Train (~1-2 h)"]
    F --> G["7 · Sample & evaluate"]
    G --> H["8 · Optional: judge,<br/>ablations"]
    H --> I["9 · Save results<br/>to GitHub"]
```

**Words you'll meet:**
**Colab** = Google's free website for running Python on their computers.
**Notebook** = a page of "cells". Some contain explanations, some contain code you run with ▶.
**Runtime** = the (temporary) computer Colab lends you.
**Drive** = your Google Drive, used as permanent storage because the runtime is wiped when it
disconnects.

---

## Step 1 · Put the code on GitHub

Colab downloads the project from GitHub, so it needs to live there first.

1. Create a free account at [github.com](https://github.com) if you don't have one.
2. Click **+** (top right) → **New repository**. Name it `mini-gpt`, choose **Public** (simplest
   for Colab), don't add a README, and click **Create repository**.
3. Upload the files. Pick **one** option:

**Option A: no command line (web upload)**
- On the new empty repository page, click the link **"uploading an existing file"**.
- Open the `mini-gpt` folder on your computer, select **everything inside it** (not the folder
  itself), and drag it onto the page. Folders are kept.
- Write a message like "Initial commit" and click **Commit changes**.
- (GitHub's web upload takes up to 100 files at once; this project has fewer.)

**Option B: with git (if you have it installed)**

```bash
cd mini-gpt
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/mini-gpt.git
git push -u origin main
```

✅ **Check:** your repository page on GitHub shows folders like `bpe`, `model`, `notebooks`
and the README.

## Step 2 · Open the notebook in Colab

1. Go to [colab.research.google.com](https://colab.research.google.com) and sign in with Google.
2. **File → Open notebook → GitHub** tab.
3. Paste your repository address (`https://github.com/YOUR_USERNAME/mini-gpt`) and press 🔍.
4. Click `notebooks/run_on_colab.ipynb`.

> 💡 Optional: **File → Save a copy in Drive** keeps your own editable copy of the notebook.

## Step 3 · Turn on the free GPU

**Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save.**

Without this, training would take days on the CPU.

## Step 4 · Run the setup cells (section 1 of the notebook)

Click a code cell and press **Shift + Enter** (or click ▶ on its left) to run it. Run cells
**in order**, waiting until each one finishes (the ▶ icon stops spinning).

| Cell | What it does | What you should see |
|---|---|---|
| 1.1 `!nvidia-smi` | shows the GPU | a table mentioning **Tesla T4**. An error means step 3 wasn't done. |
| 1.2 Mount Drive | connects your Google Drive | a pop-up asking for permission: allow it. Then `Mounted at /content/drive`. |
| 1.3 Clone & install | **first edit the line** `REPO_URL = "https://github.com/YOUR_GITHUB_USERNAME/mini-gpt.git"` with your username, then run | `Cloning into '/content/mini-gpt'...` and pip installing packages |
| 1.4 Storage | tells the scripts where to put files | a printed dictionary of `MINIGPT_...` paths |

**Section 2 · Tests:** runs the automatic checks in ~10 seconds. You should see
`61 passed`. If anything fails, see [chapter 12](12-troubleshooting-and-faq.md).

## Step 5 · Prepare the data (section 3)

```text
!python -m data.prepare --vocab_size 4096 --backup_dir {DRIVE_ROOT}/data
```

**First time: ~20-30 minutes.** You'll see, in order:

1. the dataset download (progress bars, ~1 GB);
2. tokenizer training: lines like `[bpe] merge 500/3839: b' happy' (count=...)`;
3. two encoding progress bars (`encode val`, then `encode train`, the long one);
4. a summary with tokens and bytes/token, then the copy to Drive.

**Next sessions: ~1 minute**: the same cell prints `restoring from backup` and copies the files
from Drive.

**3.1 (optional) tokenizer comparison:** ~5 minutes, then shows a table comparing our tokenizer
with Hugging Face's.

## Step 6 · Train the model (section 4)

```text
USE_COMPILE = False
!python train.py --config configs/main.yaml
```

This is the long one (**roughly 1-2 hours**). The cell prints a header with the exact parameter
count (12,318,720), then a line every 20 steps and an evaluation every 500 steps (chapter 7.12
explains every number). Things to check:

- the very first `[eval]` line shows a loss near **8.3** ✅
- the loss falls quickly in the first few hundred steps, then slowly ✅
- `val` stays close to `train` ✅
- `tok/s` is your speed: 10,000 steps × 32,768 tokens ÷ (tok/s) = total seconds

> **If Colab disconnects** (closed laptop, idle timeout, session limit): nothing is lost
> except at most ~500 steps. Open the notebook again, **re-run section 1 (setup) and the data
> cell** (it restores from Drive in a minute), then **run the training cell again**. It prints
> `RESUMED from step ...` and continues. You can repeat this as often as needed.

> 💡 Setting `USE_COMPILE = True` before starting makes training faster after about a minute of
> compilation.

## Step 7 · Generate stories and evaluate (sections 5 and 6)

**Section 5** writes three stories from a prompt. Change the text after `--prompt` and
re-run to try your own beginnings. Options are listed in [chapter 8](08-generating-text.md#85-try-it).

**Section 6** (`evaluate.py`, ~5 min) prints the validation loss, perplexity and bits per byte,
two example stories, and the KV-cache speed-up, and saves everything to
`MyDrive/mini-gpt/results/main/`.

## Step 8 · Optional extras

### 6.1 AI judge (needs an Anthropic API key)

1. Get a key from the Anthropic Console (paid per use).
2. In Colab, click the **🔑 key icon** in the left sidebar → **Add new secret**.
3. Name: `ANTHROPIC_API_KEY`, Value: your key, and switch on **Notebook access**.
4. Run the judge cell. Without a key it simply prints that it's skipping.

### 7 · Ablations (~1.5-2.5 hours in total)

Change `RUN_ABLATIONS = False` to `True` and run the cell. It trains 7 small models one after
another and makes the comparison plots. It can be interrupted and resumed like training. To
split it over several sessions, run one group at a time by editing the command:

```text
!python run_ablations.py --groups model_size --data_backup_dir {DRIVE_ROOT}/data
```

Groups: `model_size`, `vocab_size`, `pos_encoding`, `weight_tying`. (`vocab_size` first spends
~10-15 minutes preparing two extra datasets.)

## Step 9 · See and save your results (sections 8 and 9)

**Section 8** displays the loss curves, ablation plots, tables and the generated stories right in
the notebook.

**Section 9** copies the results into the project folder, fills in the README's ⏳
placeholders, and downloads `mini-gpt-results.zip` to your computer. To publish them on GitHub:

- **Web:** unzip, then on GitHub go to your repository → **Add file → Upload files** → drag in
  the `results` folder and `README.md` → **Commit changes**.
- **git:** unzip over your local `mini-gpt` folder, then
  `git add results README.md && git commit -m "Add results" && git push`.

Your GitHub page now shows your real numbers, plots and stories. 🎉

---

## Where everything lives on Google Drive

```text
MyDrive/mini-gpt/
├── data/                         ← backup of the tokenized datasets (restored each session)
│   └── tinystories_v4096/  tokenizer.json, train.bin, val.bin, meta.json
├── runs/                         ← one folder per training run
│   └── main/
│       ├── ckpt_latest.pt        ← the checkpoint (model + optimizer + ...)
│       ├── train_log.csv         ← every-20-steps log
│       ├── eval_log.csv          ← every-500-steps evaluation
│       ├── config.yaml, tokenizer.json, summary.json
└── results/                      ← plots, tables, samples (what you publish)
    ├── tokenizer_comparison.md
    ├── main/   metrics.json, loss_curve.png, samples.md, kv_cache_benchmark.json
    └── ablations/   model_size.png, ..., summary.md
```

## Running on your own computer instead

If you have an NVIDIA GPU (or just want to try things on CPU with tiny settings):

```bash
pip install -r requirements.txt
python -m pytest                                    # tests
python -m data.prepare --vocab_size 4096            # data (needs ~3 GB disk)
python train.py --config configs/main.yaml          # train
python sample.py --config configs/main.yaml --prompt "Once upon a time"
python evaluate.py --config configs/main.yaml
```

A quick CPU experiment (minutes, not hours; the stories will be poor):

```bash
python train.py --config configs/main.yaml --set run_name=tiny train.max_steps=200 \
       model.n_layer=2 model.n_embd=128 model.n_head=4 train.batch_size=16
```

---

[← Previous](09-evaluation-and-experiments.md) · [Index](README.md) · [Next: Code tour →](11-code-tour.md)
