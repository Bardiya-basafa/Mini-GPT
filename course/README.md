# Mini-GPT hands-on course 🧸

A step-by-step course that explains **every line of every file** in this project, simply enough
for a complete beginner, where **every step is something you run yourself**. It has two parts:

- **Lessons** (`lessons/L00…L22`): the project itself, in the order you'd build it.
- **Tool tutorials** (`tools/T01…T16`): one short tutorial for each tool or service the project
  uses (Python, NumPy, PyTorch, git, Colab, ...).

Prefer reading to doing? The concept tutorial in [`docs/`](../docs/README.md) explains the ideas
with pictures; the course is where you work with the actual code.

---

## How to use it

1. **Open a notebook.** On your computer: `pip install -r requirements.txt jupyter`, then run
   `jupyter lab` in the project folder and open `course/`. On Colab: File → Open notebook → GitHub →
   your repository → pick a notebook from `course/` (set `REPO_URL` in its first cell).
2. **Run the first cell** (⚙️ SETUP) every time you open a notebook.
3. **Run the cells top to bottom** with **Shift + Enter**. Grey 📄 boxes print the project's real code
   with line numbers; the table under each box explains every line, first precisely and then
   *like you're 5* 🧸; then a ▶ **Try it** cell lets you run that exact piece.
4. **Do the ✍️ exercises** (solutions are hidden under "Show solution") and the ✅ quiz.
5. When a lesson lists tool tutorials under **Do these first**, do those first.

Everything runs on a **normal laptop CPU** in seconds to minutes: the lessons use small toy stories
and a tiny model instead of the 2 GB dataset. Everything they create goes into `course/_work/`
(never committed, safe to delete). Only **L22** needs Colab's free GPU.

---

## The map

```mermaid
flowchart TD
    subgraph TOOLS["Tool tutorials"]
        T01["T01 Python from zero"] --- T02["T02 Terminal, pip, venv"] --- T03["T03 git & GitHub"] --- T04["T04 Jupyter, Colab, Drive"]
        T05["T05 NumPy"] --- T06["T06 PyTorch"] --- T07["T07 Regex"] --- T08["T08 Files & formats"]
        T09["T09 argparse"] --- T10["T10 multiprocessing & subprocess"] --- T11["T11 Hugging Face"] --- T12["T12 matplotlib"]
        T13["T13 pytest"] --- T14["T14 Weights & Biases"] --- T15["T15 Claude API"] --- T16["T16 Markdown & Mermaid"]
    end
    subgraph LESSONS["Lessons"]
        L00["L00 Start here"] --> L01["L01-L04 Tokenizer"] --> L05["L05 Paths & configs"] --> L06["L06-L07 Data"]
        L06 --> L08["L08-L11 Model & generation"] --> L12["L12 Checkpoints & logs"] --> L13["L13-L14 Training"]
        L13 --> L15["L15-L16 Sampling & evaluation"] --> L17["L17-L19 Ablations, judge, tools"] --> L20["L20 Tests"] --> L21["L21-L22 Colab & the real run"]
    end
    T01 -.-> L00
```

## Lessons

| # | Notebook | Covers (every line of) | Do first | Time |
|---|---|---|---|---|
| L00 | [Start here](lessons/L00_start_here_and_project_files.ipynb) | `requirements.txt`, `.gitignore`, `pytest.ini`, `LICENSE`, `__init__.py` files | T01, T04 | 30 min |
| L01 | [Tokenizer 1: pattern & merging](lessons/L01_tokenizer_1_pattern_and_merging.ipynb) | `bpe/tokenizer.py` 1-116 | T07 | 45 min |
| L02 | [Tokenizer 2: training](lessons/L02_tokenizer_2_training.ipynb) | `bpe/tokenizer.py` 118-247 | L01 | 60 min |
| L03 | [Tokenizer 3: encode, decode, save](lessons/L03_tokenizer_3_encode_decode_save.ipynb) | `bpe/tokenizer.py` 249-398 | T08 | 45 min |
| L04 | [Tokenizer 4: vs Hugging Face](lessons/L04_tokenizer_4_compare_with_huggingface.ipynb) | `bpe/compare_hf.py` | T09, T10, T11 | 35 min |
| L05 | [Paths & configs](lessons/L05_paths_and_configs.ipynb) | `utils/paths.py`, `model/config.py`, `utils/config.py`, `configs/main.yaml`, `configs/eval_prompts.yaml` | T08 | 50 min |
| L06 | [Data 1: prepare](lessons/L06_data_1_prepare.ipynb) | `data/prepare.py` | T05, T10, T11 | 60 min |
| L07 | [Data 2: batches](lessons/L07_data_2_dataset_and_batches.ipynb) | `data/dataset.py` | T05, T06 | 40 min |
| L08 | [Model 1: KV cache & RoPE](lessons/L08_model_1_kvcache_and_rope.ipynb) | `model/gpt.py` 1-109 | T06 | 50 min |
| L09 | [Model 2: attention](lessons/L09_model_2_attention.ipynb) | `model/gpt.py` 111-199 | L08 | 60 min |
| L10 | [Model 3: MLP, block, GPT](lessons/L10_model_3_mlp_block_gpt.ipynb) | `model/gpt.py` 202-387 | L09 | 75 min |
| L11 | [Generation](lessons/L11_generation.ipynb) | `model/generate.py` | L10 | 50 min |
| L12 | [Checkpoints & logging](lessons/L12_checkpoints_and_logging.ipynb) | `utils/checkpoint.py`, `utils/logging_utils.py` | T14 | 40 min |
| L13 | [Training 1: setup](lessons/L13_training_1_setup.ipynb) | `train.py` 1-183 | T06 | 60 min |
| L14 | [Training 2: loop & resume](lessons/L14_training_2_loop_and_resume.ipynb) | `train.py` 184-408 | L13 | 75 min |
| L15 | [Sampling](lessons/L15_sample.ipynb) | `sample.py` | T09 | 30 min |
| L16 | [Evaluation & plots](lessons/L16_evaluate_and_plotting.ipynb) | `evaluate.py`, `utils/plotting.py` | T12 | 60 min |
| L17 | [Ablations](lessons/L17_ablations.ipynb) | `run_ablations.py`, `configs/ablations/*.yaml` | T10 | 50 min |
| L18 | [LLM judge](lessons/L18_llm_judge.ipynb) | `llm_judge.py` | T15 | 35 min |
| L19 | [README & figure tools](lessons/L19_readme_and_figures_tools.ipynb) | `utils/update_readme.py`, `docs/make_figures.py` | T07, T12, T16 | 60 min |
| L20 | [Tests](lessons/L20_tests.ipynb) | all of `tests/` | T13 | 75 min |
| L21 | [The Colab notebook](lessons/L21_colab_notebook.ipynb) | `notebooks/run_on_colab.ipynb` (all cells) | T02, T04 | 40 min |
| L22 | [Capstone: the real GPU run](lessons/L22_capstone_real_run.ipynb) | running everything for real and reading your results | T03, T04 | ~3 h |

## Tool tutorials

| # | Notebook | Used in |
|---|---|---|
| T01 | [Python from zero](tools/T01_python_from_zero.ipynb) | everywhere |
| T02 | [Terminal, pip, virtual environments](tools/T02_terminal_pip_and_venv.ipynb) | setup, every `!command` |
| T03 | [git & GitHub](tools/T03_git_and_github.ipynb) | publishing the project, Colab setup |
| T04 | [Jupyter, Google Colab & Drive](tools/T04_jupyter_colab_and_drive.ipynb) | the notebooks, training on a GPU |
| T05 | [NumPy](tools/T05_numpy.ipynb) | `data/`, `train.py` |
| T06 | [PyTorch](tools/T06_pytorch.ipynb) | `model/`, `train.py`, everything with tensors |
| T07 | [Regular expressions](tools/T07_regular_expressions.ipynb) | `bpe/tokenizer.py`, `utils/update_readme.py` |
| T08 | [Files, paths, JSON, CSV, YAML](tools/T08_files_paths_json_csv_yaml.ipynb) | configs, logs, results, tokenizer files |
| T09 | [argparse command-line scripts](tools/T09_argparse_command_line_scripts.ipynb) | every script's `main()` |
| T10 | [multiprocessing, subprocess & tqdm](tools/T10_multiprocessing_and_tqdm.ipynb) | `data/prepare.py`, `bpe/compare_hf.py`, `run_ablations.py` |
| T11 | [Hugging Face datasets & tokenizers](tools/T11_huggingface_datasets_and_tokenizers.ipynb) | downloading TinyStories, tokenizer comparison |
| T12 | [matplotlib](tools/T12_matplotlib.ipynb) | `utils/plotting.py`, `docs/make_figures.py` |
| T13 | [pytest](tools/T13_pytest.ipynb) | `tests/` |
| T14 | [Weights & Biases](tools/T14_weights_and_biases.ipynb) | optional `--wandb` logging |
| T15 | [The Claude API](tools/T15_claude_api.ipynb) | optional `llm_judge.py` |
| T16 | [Markdown & Mermaid](tools/T16_markdown_and_mermaid.ipynb) | README, docs |

---

## "Every line" is checked

`course/check_coverage.py` reads all lesson notebooks and verifies that every non-blank line of every
project file (and every cell of the Colab notebook) is shown in some lesson:

```bash
python course/check_coverage.py
```

If you change the project's code, run it again: it lists any lines the lessons no longer show.
