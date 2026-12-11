# Glossary

Every technical term used in this project, in plain words. The chapter in brackets explains it
in detail.

[← Index](README.md)

---

| Term | Meaning |
|---|---|
| **Ablation** | An experiment that changes one design choice and keeps everything else equal, to see whether that choice matters. [9] |
| **Activation function** | A simple non-linear function (ReLU, GELU) applied between layers, so the network can learn more than straight-line relationships. [2] |
| **Adam / AdamW** | The optimizer: gradient descent with momentum and per-parameter step sizes. AdamW adds weight decay. [2, 7] |
| **Attention** | The mechanism that lets each token gather information from other (earlier) tokens via queries, keys and values. [5] |
| **Autocast** | PyTorch feature that runs suitable operations in 16-bit precision automatically. [7] |
| **Autoregressive** | Generating one token at a time, each time feeding the output back in as input. [1] |
| **Backpropagation / backward pass** | Computing the gradient of the loss for every parameter by applying the chain rule backwards through the network. [2] |
| **Batch** | A group of examples processed together in one step (here 64 snippets of 256 tokens). [2, 7] |
| **bf16 (bfloat16)** | A 16-bit number format with a large range. Not fast on a T4, so we use fp16. [7] |
| **Bias** | The added vector `b` in a linear layer `Wx + b`. [2] |
| **Bits per byte (BPB)** | Average bits the model needs per byte of text. Comparable across tokenizers. [9] |
| **block_size** | The context length: the maximum number of tokens the model sees at once (256). [6] |
| **BPE (Byte Pair Encoding)** | Tokenizer algorithm that repeatedly merges the most frequent pair of neighbouring tokens. [3] |
| **Byte** | A number from 0 to 255. Text is stored as bytes using UTF-8. [3] |
| **Causal mask** | Stops each token from attending to future tokens. [5] |
| **Checkpoint** | A saved snapshot of everything needed to resume training (weights, optimizer, step, random states, config). [7] |
| **Colab** | Google's free browser-based Python environment with GPUs. [10] |
| **Context / context window** | The tokens the model can look at when predicting the next one (up to 256). [6] |
| **Cosine decay** | Lowering the learning rate along a cosine curve during training. [7] |
| **Cross-entropy loss** | −ln(probability given to the correct next token), averaged. The training objective. [7] |
| **CUDA** | NVIDIA's platform for running computations on its GPUs. |
| **Decoding strategy** | The rule for choosing the next token from the probabilities (greedy, temperature, top-k, top-p). [8] |
| **Decoder-only** | A Transformer that only has causal self-attention, like GPT. [5] |
| **Dropout** | Randomly zeroing some values during training to reduce overfitting. Set to 0 here (no data is repeated). [6] |
| **Embedding** | A learned vector representing a token (or a position). [4] |
| **Epoch** | One full pass over the training data. [2] |
| **Evaluation / validation set** | Data never used for training, used to measure real performance. [2, 9] |
| **fp16 / fp32** | 16-bit / 32-bit floating-point numbers. fp16 is faster on GPUs but has a limited range. [7] |
| **Forward pass** | Running inputs through the network to get outputs and the loss. [2] |
| **GELU** | The smooth activation function used in the MLP. [2, 6] |
| **GPT** | Generative Pre-trained Transformer: a decoder-only Transformer trained to predict the next token. [1] |
| **GPU** | Graphics processor with thousands of cores, ideal for the matrix multiplications in neural networks. [2] |
| **Gradient** | For each parameter: which direction (and how strongly) to change it to reduce the loss. [2] |
| **Gradient accumulation** | Adding up gradients from several small batches before one update, to simulate a bigger batch. [7] |
| **Gradient clipping** | Scaling gradients down if their total size exceeds a limit (1.0), to avoid giant steps. [7] |
| **GradScaler** | Multiplies the loss before the backward pass so small fp16 gradients don't become zero. [7] |
| **Greedy decoding** | Always picking the most likely next token. [8] |
| **Head (attention head)** | One of several parallel attention computations, each on a slice of the vector. [5] |
| **Hugging Face** | A company/platform hosting datasets and models. We only use its `datasets` library to download TinyStories (and `tokenizers` for a comparison). |
| **Hyperparameter** | A setting chosen by us rather than learned (learning rate, layers, batch size...). |
| **Inference** | Using a trained model (e.g. generating text), as opposed to training it. |
| **KV cache** | Stored keys and values of earlier tokens, so generation only processes the newest token. [8] |
| **LayerNorm** | Rescales each token's vector to mean 0 and standard deviation 1, keeping numbers stable. [6] |
| **Learning rate** | How big each parameter update step is. [2, 7] |
| **LLM** | Large language model. |
| **LM head** | The final linear layer that turns each vector into one score per vocabulary token. [6] |
| **Logits** | Raw (pre-softmax) scores for every possible next token. [6] |
| **Loss** | A single number measuring how wrong the model is. Training minimises it. [2] |
| **Memory map (memmap)** | Using a file on disk as if it were an array in memory; only the parts you touch are read. [7] |
| **Merge** | One BPE step: two tokens that often appear together become a new token. [3] |
| **MLP / feed-forward** | Two linear layers with GELU in between, applied to each token separately. [6] |
| **Multiprocessing** | Using several CPU cores in parallel (used for tokenizing the dataset). [3] |
| **nats** | Unit of information using the natural log (ln). 1 nat ≈ 1.44 bits. [9] |
| **Optimizer** | The algorithm that updates parameters from gradients (AdamW here). [2] |
| **Overfitting** | Doing well on training data but badly on new data, i.e. memorising instead of learning. [2] |
| **Parameter** | An adjustable number in the network (a weight or bias). The main model has 12,318,720. [2] |
| **Perplexity** | e^loss: roughly how many tokens the model is choosing between. [9] |
| **Positional encoding** | How the model knows each token's position: learned embeddings or RoPE. [4] |
| **Pre-LN** | Placing LayerNorm before each sub-layer (as in GPT-2) for stable training. [6] |
| **Pre-tokenization** | Splitting text into word-like chunks (with a regex) before BPE. [3] |
| **Prompt** | The text you give the model to continue. [1, 8] |
| **PyTorch** | The Python deep-learning library used throughout. [2] |
| **Query / Key / Value** | The three vectors each token produces for attention: what it seeks, what it offers, what it passes on. [5] |
| **Residual connection** | Adding a sub-layer's output to its input (`x + f(x)`), creating a "conveyor belt" through the network. [6] |
| **Resume** | Continuing training from the latest checkpoint after an interruption. [7] |
| **RoPE** | Rotary Position Embedding: encodes position by rotating query/key vectors. [4] |
| **Runtime (Colab)** | The temporary machine Colab gives you. Wiped when the session ends. [10] |
| **Seed** | A number that fixes the random number generator, making results reproducible. |
| **Self-supervised learning** | Learning from raw data where the "labels" come from the data itself (the next token). [1] |
| **Softmax** | Turns a list of scores into probabilities that are positive and sum to 1. [5] |
| **Special token** | A token not made of text bytes, like `<\|endoftext\|>`, marking story boundaries. [3] |
| **SDPA** | `scaled_dot_product_attention`: PyTorch's fast fused attention function. [5] |
| **Step** | One optimizer update. [2] |
| **T4** | The NVIDIA GPU in free Colab (16 GB memory, fast fp16). [2] |
| **Temperature** | Divides the scores before softmax. Lower = safer, higher = more random. [8] |
| **Tensor** | A multi-dimensional array of numbers (PyTorch's basic data type). [2] |
| **TinyStories** | A dataset of ~2 million simple children's stories (Eldan & Li, 2023). [1] |
| **Token / token id** | A piece of text (word or word-part) and its number in the vocabulary. [3] |
| **Tokenizer** | Converts text to token ids and back. [3] |
| **top-k / top-p** | Sampling only from the k most likely tokens / from the smallest set reaching probability p. [8] |
| **torch.compile** | Optional PyTorch feature that speeds the model up by fusing operations. [7] |
| **Transformer** | The neural-network architecture built from attention and MLP blocks (Vaswani et al., 2017). [6] |
| **uint16** | Unsigned 16-bit integer (0 to 65,535). How token ids are stored on disk. [7] |
| **UTF-8** | The standard way to store text as bytes (1-4 bytes per character). [3] |
| **Validation loss** | The loss on stories the model never trained on. The main quality number. [9] |
| **Vocabulary (V)** | The set of all tokens the tokenizer knows (4096 in the main model). [3] |
| **Warmup** | Starting with a tiny learning rate and increasing it over the first steps. [7] |
| **Weight decay** | Shrinking weights slightly towards zero each step, a form of regularisation. [7] |
| **Weight tying** | Using the same matrix for the token embedding and the LM head. [6] |
| **Weights & Biases (wandb)** | Optional online service for live training charts. [7] |

---

[← Index](README.md)
