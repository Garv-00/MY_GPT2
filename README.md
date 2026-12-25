# GPT-2 (124M) Replication in PyTorch

A from-scratch replication of **GPT-2 (124M)**, written entirely in **Python** with PyTorch. The project covers the full pipeline: dataset preparation, model definition, training, benchmark evaluation, and text generation. The finished model is published on **Hugging Face** as **Cat_GPT2**, so anyone can load it in two lines (see [Use the Model](#use-the-model)).

The architecture follows the GPT-2 design and is checked against the **original OpenAI GPT-2 weights** (the model can load them directly). Training on FineWeb-Edu **matches and slightly beats the original GPT-2 (124M) baseline**, evaluated with validation loss and the **HellaSwag** benchmark.

---

## Highlights

- **GPT-2 (124M) built from scratch**: 12 layers, 12 attention heads, 768-dim embeddings, 1024-token context.
- **Loads the original OpenAI GPT-2 weights** to verify correctness and to serve as a baseline.
- **Trained on FineWeb-Edu (10B tokens)** for roughly one epoch (19,073 steps at ~0.5M tokens per step).
- **HellaSwag evaluation** run periodically during training, plus validation loss and generated samples.
- **Trained without a data center**: started on a single consumer GPU (RTX 4060, 8 GB) and finished on a 20 GB slice of an A100 on the AIKosh cloud, using CUDA, Flash Attention, and **bfloat16 mixed precision**. This trades a little numerical precision for much faster training and lower memory use.
- **Resumable training**: a checkpoint (model, optimizer, step, data shard and position) is saved every 100 steps and on exit, so power cuts and session limits cost very little.
- **Low-VRAM training**: each micro-batch runs in small chunks, so the full 524,288-token batch fits in 8 GB.
- **Published in the standard Hugging Face format** (`safetensors` + `config.json`), loadable with `transformers`.
- **Light fine-tuning** applied after pretraining.
- **Multi-GPU ready**: the training script also supports DDP via `torchrun`, though all runs here used one GPU.

---

## Results

The reproduction reaches the same level as the original GPT-2 (124M) baseline and ends slightly ahead of it.

| Model                           | Parameters | Val loss |
| ------------------------------- | ---------: | -------: |
| OpenAI GPT-2 (original weights) |       124M |     3.12 |
| **This replication (Cat_GPT2)** |       124M | **3.05** |

HellaSwag accuracy (length-normalized) is logged every 250 steps to `log/log.txt`.

| Model                         | HellaSwag accuracy |
| ----------------------------- | -----------------: |
| OpenAI GPT-2 (124M)           |             0.2956 |
| **This replication (Cat_GPT2)** |       **0.3042** |

The OpenAI number was measured with this repo's own `hellaswag.py` (2,968 of 10,042 correct). The replication scores **0.3042** at the final step, with a best of **0.3059** at step 18,000. It stays above the OpenAI baseline from step 14,000 onward.

### Training progress

Validation loss and HellaSwag at a few points of the run (from the training log that the script writes to `log/log.txt`):

| Step   | Val loss | HellaSwag |
| ------ | -------: | --------: |
| 1,000  |   4.1354 |    0.2526 |
| 2,000  |   3.6477 |    0.2656 |
| 5,000  |   3.3360 |    0.2766 |
| 10,000 |   3.1759 |    0.2880 |
| 15,000 |   3.0877 |    0.3004 |
| 19,072 |   3.0546 |    0.3042 |

---

## Project Structure

| File                | Purpose                                                                                                  |
| ------------------- | -------------------------------------------------------------------------------------------------------- |
| `fineweb.py`        | Downloads and tokenizes the FineWeb-Edu 10B dataset into shards                                          |
| `train_gpt2.py`     | Final training script: GPT-2 model, data loader, optimizer, training loop, resume, Hugging Face export   |
| `train_gpt2.ipynb`  | The same training code split into notebook cells (for Jupyter and cloud notebooks)                       |
| `hellaswag.py`      | HellaSwag benchmark evaluation (also imported by the training script)                                    |
| `hellaswag.ipynb`   | Notebook version of the HellaSwag evaluation                                                             |
| `play.py`           | Text generation and experimenting with the model                                                         |
| `train.py`          | The original first version of the training script (no resume, no chunking)                               |
| `train_Resume.py`   | An earlier resumable version, kept for reference                                                         |

---

## Tech Stack

- **Language:** Python
- **Framework:** PyTorch
- **Tokenizer:** `tiktoken` (GPT-2 BPE)
- **Model format:** `safetensors`, Hugging Face `transformers`
- **Dependency management:** [uv](https://github.com/astral-sh/uv)

---

## Setup

```bash
git clone https://github.com/Garv-00/MY_GPT2
cd MY_GPT2
uv sync
```

An NVIDIA GPU with CUDA is recommended. Development and the first part of the training were done on an RTX 4060.

---

## Usage

1. **Prepare the dataset**

   ```bash
   uv run fineweb.py
   ```

   Downloads FineWeb-Edu 10B and tokenizes it into shards in `edu_fineweb10B/`. If the folder is missing, `train_gpt2.py` downloads the tokenized shards by itself.

2. **Train the model**

   ```bash
   uv run train_gpt2.py
   ```

   Lower the memory use with the chunk size (samples per forward/backward pass, it must divide the micro-batch of 32). The effective batch stays 524,288 tokens whatever you pick:

   ```bash
   # Linux / macOS
   CHUNK_SIZE=2 uv run train_gpt2.py
   # Windows PowerShell
   $env:CHUNK_SIZE=2; uv run train_gpt2.py
   ```

   Stopped or crashed? Run the same command again. It resumes from `log/latest.pt`.

   On multiple GPUs:

   ```bash
   torchrun --standalone --nproc_per_node=n train_gpt2.py (n = number of GPU's/Parallel Processses)
   ```

3. **Evaluate on HellaSwag**

   ```bash
   uv run hellaswag.py
   ```

4. **Generate text / experiment**
   ```bash
   uv run play.py
   ```

---

## How It Was Trained

**Hardware and speed**

| Stage | Hardware                                            | Speed                | Time per step |
| ----- | --------------------------------------------------- | -------------------: | ------------: |
| Start | NVIDIA RTX 4060 (8 GB), local                       |   ~23,000 tokens/s   |        ~22.5 s |
| Finish | 20 GB slice of an NVIDIA A100 (AIKosh cloud, MIG)  |   ~65,000 tokens/s   |         ~8 s   |

The run was moved from the 4060 to the cloud GPU by copying `log/latest.pt` and resuming. Training continued from the same step and the same data position.

**Recipe**

| Setting              | Value                                                                    |
| -------------------- | ------------------------------------------------------------------------ |
| Data                 | FineWeb-Edu, 10B-token sample (99 train shards + 1 validation shard)     |
| Steps                | 19,073 (about one epoch)                                                 |
| Batch size           | 524,288 tokens per step (micro-batch 32 x 1024, 16 accumulation steps)   |
| Optimizer            | AdamW, betas (0.9, 0.95), weight decay 0.1 on 2D weights, grad clip 1.0  |
| Learning rate        | 715 warmup steps to 6e-4, cosine decay to 6e-5                           |
| Precision            | bfloat16 autocast, TF32 matmuls                                          |
| Seed                 | 911                                                                      |

**How it fits in 8 GB.** The 32-sample micro-batch is split into chunks (4 samples per pass on the 4060). Gradients accumulate across the chunks, with the loss scaled to match, so the maths is the same as one big batch. A bigger chunk size is just faster on a GPU with more memory.

**How it survives interruptions.** `log/latest.pt` holds the model, optimizer, step, current data shard and position. It is written every 100 steps (to a temporary file, then swapped in, so a crash mid-save cannot corrupt it) and again when the script is stopped. A step that was only partly done is thrown away and redone on resume.

---

## Use the Model

The trained model is on Hugging Face: **[davidputra6000cc/Cat_GPT2](https://huggingface.co/davidputra6000cc/Cat_GPT2)**. It uses the standard GPT-2 layout, so it works with `transformers` and the stock GPT-2 tokenizer.

```python
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("davidputra6000cc/Cat_GPT2")

inputs = tokenizer("Hello, I'm a language model,", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=40, do_sample=True, top_k=50)
print(tokenizer.decode(output[0]))
```

Download only the files:

```bash
hf download davidputra6000cc/Cat_GPT2 --local-dir Cat_GPT2
```

**Good to know:** Cat_GPT2 is a small *base* model. It continues text, it does not follow instructions or chat. It was trained on educational web text (FineWeb-Edu) with a 1024-token context, so expect GPT-2-level output.

---

## Implementation Details

**Model**

- Decoder-only Transformer with pre-LayerNorm blocks and residual connections.
- Causal self-attention using PyTorch's fused `scaled_dot_product_attention` (Flash Attention).
- GELU activation (tanh approximation), as in the original GPT-2.
- Token embedding and output head share weights.
- GPT-2 style initialization: std 0.02, with residual projections scaled by `(2 * n_layer)^-0.5`.
- Vocabulary padded from 50,257 to 50,304 for more efficient GPU kernels. The padding rows are cut off when the model is exported.

**Training**

- Total batch size of 524,288 tokens (2^19), built from micro-batches of 32 x 1024 tokens with gradient accumulation (16 steps). Each micro-batch is processed in small chunks to save VRAM.
- AdamW (fused on CUDA) with betas (0.9, 0.95), weight decay 0.1 applied only to 2D weights, and gradient clipping at 1.0.
- Learning rate: linear warmup for 715 steps to 6e-4, then cosine decay to 6e-5 over 19,073 steps.
- bfloat16 autocast and TF32 matmuls for speed on a consumer GPU. An optional compile flag is available in `train_gpt2.py` (it turns off the HellaSwag and sampling blocks).

**Evaluation and monitoring**

- Validation loss, HellaSwag accuracy, and sample generations (top-k = 50) every 250 steps.

**Checkpoints and export**

- `log/latest.pt`: full resume checkpoint, saved every 100 steps and on exit. Not meant for sharing.
- `log/catGPT/`: the shareable model in Hugging Face format (`model.safetensors` + `config.json`), refreshed together with `latest.pt`. The weights are converted to the Hugging Face GPT-2 layout when saved.

---

## References and Resources

- Vaswani et al., **[Attention Is All You Need](https://arxiv.org/abs/1706.03762)** (2017)
- Radford et al., **[Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)** (GPT-2, 2019)
- Brown et al., **[Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)** (GPT-3, 2020)
- Zellers et al., **[HellaSwag: Can a Machine Really Finish Your Sentence?](https://arxiv.org/abs/1905.07830)** (2019)
- Andrej Karpathy, **[Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU)**, the video this project follows
- **[FineWeb-Edu dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)** (Hugging Face)
- OpenAI GPT-2 pretrained weights (used for validation and as a baseline)