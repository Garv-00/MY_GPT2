from dataclasses import dataclass
import torch 
import torch.nn as nn 
from torch.nn import functional as F
import math 
import time
import inspect
import os
from hellaswag import render_example, iterate_examples
try:
    from safetensors.torch import save_file # used to save the shareable model (log/catGPT/model.safetensors)
except ImportError:
    raise SystemExit("safetensors is missing, run: pip install safetensors")

# Attempt to auto detect the device
device = 'cpu' 
if torch.cuda.is_available():
    device = 'cuda'
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = 'mps' 
print(f"using device: {device}")

class CasualSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # Key, Query, Value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.GPT2_SCALE_INIT = 1
        # Regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # Not really a 'bias', more of a mask, but folliwing the naming convention of the OpenAI/HF through 
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # Calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # nh is "Number of heads", hs is "head size" and C (number of channels) = nh * hs
        # e.g in GPT-2 (124M) model nh = 12, hs = 64, C = 768
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # Attention (materializws the larger (T,T) matrix for all the queries and keys)
        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T ,T)
        # att = (q @ k.transpose(-2,-1)) * (1.0 / math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:,:,:T,:T] == 0 , float('-inf'))
        # att = F.softmax(att , dim=-1)
        # y = att @ v # (B ,nh ,T ,T) x (B ,nh ,T ,hs) -> (B ,nh ,T ,hs)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True) # using Flash Attention to Fuse kernal(Basically Faster)

        y = y.transpose(1 , 2).contiguous().view(B,T,C) # re-assemble all head outputs side by side

        # output projection
        y = self.c_proj(y)
        return y
    
class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh') # using the tanh approximation as gpt2 originally used this
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.GPT2_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x



class Block(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CasualSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024 # max sequential length
    vocab_size: int = 50257 # number od tokens: 50,000 BPE merges + 256 bytes tokens + 1 <|endoftext|> token
    n_layer: int = 12 # number of layers
    n_head: int = 12 # number of heads 
    n_embd: int = 768 # number of embedding dimension

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight sharing scheme
        self.transformer.wte.weight = self.lm_head.weight

        # init params
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'GPT2_SCALE_INIT'):
                std *= (2 *self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(self, idx, targets=None):
        # idx is of shape (B, T)
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        # forward the token and posisition embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device) # shape (T)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (T, n_embd)
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (B, T, n_embd)
        x = tok_emb + pos_emb
        # forward the blocks of the transformer
        for block in self.transformer.h:
            x = block(x)
        # forward the final layernorm and the classifier
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # (B, T, vocab_size)
        loss = None
        if targets is not None:
            # reshape the logits and targets to be (B*T, vocab_size) and (B*T,) respectively
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
 
    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        return optimizer

# get a data batch
import tiktoken
import numpy as np

def load_tokens(filename):
    npt = np.load(filename)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt

class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {'train', 'val'}

        # get shards filenames
        data_root = "edu_fineweb10B"
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards) > 0, f"no shards found in split {split}"
        if master_process:
            print(f"found {len(shards)} shards for split {split}")
        self.reset()

        # at init load tokens from disk and store them in memory
        # with open ('The Complete GOT.txt', 'r') as f:
        #     text = f.read()
        # enc = tiktoken.get_encoding('gpt2')
        # tokens = enc.encode(text)
        # self.tokens = torch.tensor(tokens)
        # print(f"loaded {len(self.tokens)} tokens")
        # print(f"1 epoch = {len(self.tokens) // (B * T)} bathches")

    def reset(self):
        # state, init at shard zero
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T # Batch and sequence length
        buf = self.tokens[self.current_position : self.current_position+(B * T)+1]
        buf = buf.to(device)
        x = buf[:-1].view(B, T) # inputs
        y = buf[1: ].view(B, T) # outputs
        # advance the position in the tensor
        self.current_position += B * T * self.num_processes
        # if loading the next batch would be out of bounds, advance to the next shard
        # FIX: the old code only reset the position, so it kept re-reading the SAME shard (overfitting)
        if self.current_position + (B * T * self.num_processes+ 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = self.B * self.T * self.process_rank
        return x, y

# helper function for HellaSwag eval
# takes tokens, mask, and logits, returns the index of the completion with the lowest loss

def get_most_likely_row(tokens, mask, logits):
    # evaluate the autoregressive loss at all positions
    shift_logits = (logits[..., :-1, :]).contiguous()
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    # now get the average loss just for the completion region (where mask == 1), in each row
    shift_mask = (mask[..., 1:]).contiguous() # we must shift mask, so we start at the last prompt token
    masked_shift_losses = shift_losses * shift_mask
    # sum and divide by the number of 1s in the mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    # now we have a loss for each of the 4 completions
    # the one with the lowest loss should be the most likely
    pred_norm = avg_loss.argmin().item()
    return pred_norm

# Below code is useful if you have multiple GPU's and wanted to run parallel processes, unfortunately i only have one 
# simple launch:
# python train_gpt2.py
# DDP launch for e.g. 8 GPUs:
# torchrun --standalone --nproc_per_node=8 train_gpt2.py

# run the training loop
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

# set up DDP (distributed data parallel).
# torchrun command sets the env variables RANK, LOCAL_RANK, and WORLD_SIZE
# (a plain "python train_gpt2.py" never sets RANK, so DDP stays off, no need to comment anything out)
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    # use of DDP atm demands CUDA, we set the device appropriately according to rank
    assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
else:
    # vanilla, non-DDP run
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    # attempt to autodetect device
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"using device: {device}")

torch.manual_seed(911)
if torch.cuda.is_available():
    torch.cuda.manual_seed(911)

enc = tiktoken.get_encoding("gpt2")

total_batch_size = 524288 # 2**19, ~0.5M, in number of tokens
B = 32 # micro batch size
T = 1024 # sequence length
# --- Low-VRAM option: each micro batch of B is processed in smaller chunks inside the loop ---
# chunk_size = samples per forward/backward pass, must divide B (1, 2, 4, 8, 16, 32). Tested default: B=32, CHUNK_SIZE=4 (8GB RTX 4060)
# set CHUNK_SIZE=2 or 1 if you get out-of-memory, raise it (8, 16, 32) if you have more VRAM (e.g. multi-GPU / big cards) for more speed
# the tokens per optimizer step stay 524288 no matter what you pick
chunk_size = int(os.environ.get("CHUNK_SIZE", 4))
assert B % chunk_size == 0, "B must be divisible by chunk_size"
num_chunks = B // chunk_size
assert total_batch_size % (B * T * ddp_world_size) == 0, "make sure total_batch_size is divisible by B * T * ddp_world_size"
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)
if master_process:
    print(f"total desired batch size: {total_batch_size}")
    print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

# --- download the dataset if it is not on this machine yet ---
# only the master process downloads, the other DDP processes wait at the barrier (so they don't all download at once)
need_download = not (os.path.isdir("edu_fineweb10B") and any(f.endswith(".npy") for f in os.listdir("edu_fineweb10B")))
if need_download and master_process:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id="davidputra6000cc/edu_fineweb10B", repo_type="dataset",
                      local_dir="edu_fineweb10B", allow_patterns=["*.npy"])
    import glob, shutil
    for f in glob.glob("edu_fineweb10B/**/*.npy", recursive=True): # DataLoaderLite wants the files directly in the folder
        if os.path.dirname(f) != "edu_fineweb10B":
            shutil.move(f, os.path.join("edu_fineweb10B", os.path.basename(f)))
if ddp:
    dist.barrier()

train_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split='train') 
val_loader = DataLoaderLite(B=B, T=T, process_rank=ddp_rank, num_processes=ddp_world_size, split="val")


torch.set_float32_matmul_precision('high') # changing the float 64 --> 32 for faster traning trading off some precision 'medium' as i am broke 

# create model
model = GPT(GPTConfig(vocab_size=50304)) # initialize a new GPT model with the default configuration
model.to(device) # move the model to GPU for faster inference
use_compile = False
if use_compile:
    model = torch.compile(model) # this compiles the code in one go no need to run back and forth
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model # always contains the 'raw' unwrapped model / For DDP

max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 715
max_steps = 19073 # 19,073 steps is ~1 epoch, if data is 10B tokens and batch size 0.5M tokens
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    if it > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)

# optimizer !
# optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device_type = device) # FOR SINGEL GPU 
optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device_type = device)  # FOR DDP

# create the log directory we will write checkpoints to and log to
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"log.txt")

# --- resume from the downloaded / previously saved checkpoint (log/latest.pt) ---
save_every = 100 # steps between resumable checkpoints (latest.pt)
ckpt_path = os.path.join(log_dir, "latest.pt")
start_step = 0
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False) # load on CPU first so the GPU memory does not spike
    raw_model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    start_step = ckpt['step'] + 1
    if 'train_shard' in ckpt:
        # new style checkpoint: restore the exact shard + position
        # 'train_pos' is saved by the master process (rank 0), so every rank adds its own offset (0 on a single GPU)
        train_loader.current_shard = ckpt['train_shard']
        train_loader.tokens = load_tokens(train_loader.shards[train_loader.current_shard])
        train_loader.current_position = ckpt['train_pos'] + train_loader.B * train_loader.T * ddp_rank
    else:
        # old style checkpoint (made before the shard fix): the shard it was looping on was already overfit,
        # so continue on a fresh shard (shard 1) from the start
        train_loader.current_shard = 1 % len(train_loader.shards)
        train_loader.tokens = load_tokens(train_loader.shards[train_loader.current_shard])
        train_loader.current_position = train_loader.B * train_loader.T * ddp_rank
    torch.manual_seed(911 + start_step)
    if master_process:
        print(f"resumed from {ckpt_path} at step {ckpt['step']}, continuing from step {start_step} (shard {train_loader.current_shard})")
    del ckpt
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if master_process and not os.path.exists(log_file): # keep the existing log (downloaded log.txt) and append to it
        open(log_file, "w").close()
else:
    with open(log_file, "w") as f: # fresh run: open for writing to clear the file
        pass

# --- save a resumable checkpoint when the script is stopped (Ctrl+C, closing the terminal, kill) ---
# a step that was only partly done when you stop is thrown away and redone from its start on resume
import atexit, signal, sys
completed_step = start_step - 1 # last step that fully finished (updated inside the loop)
completed_pos = train_loader.current_position
completed_shard = train_loader.current_shard
saved_step = start_step - 1 # last step already written to latest.pt

# two different files are saved:
#   log/catGPT/            : the shareable model in the standard Hugging Face GPT-2 format = model.safetensors + config.json.
#                            ONLY the weights (no optimizer, step or shard info), safetensors cannot run code when loaded. This folder is what you upload.
#                            Anyone can then use it with:  GPT2LMHeadModel.from_pretrained("<your-username>/catGPT")
#   log/latest.pt          : training-resume file (model + optimizer + step + data shard + data position). Only for resuming, do NOT share it.
import json
hf_dir = os.path.join(log_dir, "catGPT")
hf_vocab_size = 50257 # real GPT-2 vocab. the model trains with 50304 (padded for speed), the 47 padding rows are cut off when exporting

def weights_for_hf(m):
    # converts our state_dict into the Hugging Face GPT2LMHeadModel layout (same key names as ours)
    # - the 4 Conv1D-style weights are stored transposed in Hugging Face (same thing from_pretrained() does in the other direction)
    # - wte is cut from 50304 to 50257 rows
    # - skipped: lm_head.weight (the same tensor as wte.weight, Hugging Face ties it again itself, safetensors does not allow shared tensors)
    #   and the attn.bias causal-mask buffers (not weights)
    transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
    out = {}
    for k, v in m.state_dict().items():
        if k == "lm_head.weight" or k.endswith(".attn.bias"):
            continue
        v = v.detach().cpu()
        if k == "transformer.wte.weight":
            v = v[:hf_vocab_size]
        elif k.endswith(transposed):
            v = v.t()
        out[k] = v.contiguous()
    return out

def save_weights():
    os.makedirs(hf_dir, exist_ok=True)
    cfg = raw_model.config
    hf_config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": hf_vocab_size,
        "n_positions": cfg.block_size,
        "n_ctx": cfg.block_size,
        "n_embd": cfg.n_embd,
        "n_layer": cfg.n_layer,
        "n_head": cfg.n_head,
        "activation_function": "gelu_new", # = the tanh GELU used in training
        "layer_norm_epsilon": 1e-5,
        "initializer_range": 0.02,
        "resid_pdrop": 0.0, # no dropout was used in training
        "embd_pdrop": 0.0,
        "attn_pdrop": 0.0,
        "bos_token_id": 50256,
        "eos_token_id": 50256,
        "tie_word_embeddings": True,
        "torch_dtype": "float32",
    }
    with open(os.path.join(hf_dir, "config.json"), "w") as f:
        json.dump(hf_config, f, indent=2)
    tmp = os.path.join(hf_dir, "model.safetensors.tmp")
    save_file(weights_for_hf(raw_model), tmp, metadata={"format": "pt"}) # metadata format=pt is required by transformers
    os.replace(tmp, os.path.join(hf_dir, "model.safetensors")) # atomic

def save_resume(step, pos, shard):
    tmp = ckpt_path + ".tmp"
    torch.save({
        'model': raw_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'config': raw_model.config,
        'step': step,
        'train_pos': pos,
        'train_shard': shard,
    }, tmp)
    os.replace(tmp, ckpt_path) # atomic: a crash mid-save cannot corrupt latest.pt

def save_on_exit():
    if master_process and completed_step >= start_step and completed_step > saved_step:
        save_resume(completed_step, completed_pos, completed_shard)
        save_weights()
        print(f"\nstopped: saved checkpoint at step {completed_step} to {ckpt_path} and the shareable model to {hf_dir}")
atexit.register(save_on_exit)
signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0)) # make a kill / terminal close go through atexit too
if hasattr(signal, "SIGBREAK"): # Ctrl+Break on Windows
    signal.signal(signal.SIGBREAK, lambda s, f: sys.exit(0))

for step in range(start_step, max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)

    # once in a while evaluate our validation loss
    if step % 250 == 0 or last_step:
        model.eval()
        val_loader.reset()
        with torch.no_grad():
            val_loss_accum = 0.0
            val_loss_steps = 20
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                # low-VRAM: run the batch in chunks inside the loop
                for x_c, y_c in zip(x.split(chunk_size), y.split(chunk_size)):
                    with torch.autocast(device_type=device, dtype=torch.bfloat16):
                        logits, loss = model(x_c, y_c)
                    loss = loss / (val_loss_steps * num_chunks)
                    val_loss_accum += loss.detach()
        if ddp:
            dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
        if master_process:
            print(f"validation loss: {val_loss_accum.item():.4f}")
            with open(log_file, "a") as f:
                f.write(f"{step} val {val_loss_accum.item():.4f}\n")

    # once in a while evaluate hellaswag
    if (step % 250 == 0 or last_step) and (not use_compile):
        num_correct_norm = 0
        num_total = 0
        for i, example in enumerate(iterate_examples("val")):
            # only process examples where i % ddp_world_size == ddp_rank
            if i % ddp_world_size != ddp_rank:
                continue
            # render the example into tokens and labels
            _, tokens, mask, label = render_example(example)
            tokens = tokens.to(device)
            mask = mask.to(device)
            # get the logits
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    logits, loss = model(tokens)
                pred_norm = get_most_likely_row(tokens, mask, logits)
            num_total += 1
            num_correct_norm += int(pred_norm == label)
        # reduce the stats across all processes
        if ddp:
            num_total = torch.tensor(num_total, dtype=torch.long, device=device)
            num_correct_norm = torch.tensor(num_correct_norm, dtype=torch.long, device=device)
            dist.all_reduce(num_total, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_correct_norm, op=dist.ReduceOp.SUM)
            num_total = num_total.item()
            num_correct_norm = num_correct_norm.item()
        acc_norm = num_correct_norm / num_total
        if master_process:
            print(f"HellaSwag accuracy: {num_correct_norm}/{num_total}={acc_norm:.4f}")
            with open(log_file, "a") as f:
                f.write(f"{step} hella {acc_norm:.4f}\n")

    # once in a while generate from the model (except step 0, which is noise)
    if ((step > 0 and step % 250 == 0) or last_step) and (not use_compile):
        model.eval()
        num_return_sequences = 4
        max_length = 32
        tokens = enc.encode("Hello, I'm a language model,")
        tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
        xgen = tokens.to(device)
        sample_rng = torch.Generator(device=device)
        sample_rng.manual_seed(42 + ddp_rank)
        while xgen.size(1) < max_length:
            # forward the model to get the logits
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    logits, loss = model(xgen) # (B, T, vocab_size)
                # take the logits at the last position
                logits = logits[:, -1, :] # (B, vocab_size)
                # get the probabilities
                probs = F.softmax(logits, dim=-1)
                # do top-k sampling of 50 (huggingface pipeline default)
                # topk_probs here becomes (5, 50), topk_indices is (5, 50)
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                # select a token from the top-k probabilities
                # note: multinomial does not demand the input to sum to 1
                ix = torch.multinomial(topk_probs, 1, generator=sample_rng) # (B, 1)
                # gather the corresponding indices
                xcol = torch.gather(topk_indices, -1, ix) # (B, 1)
                # append to the sequence
                xgen = torch.cat((xgen, xcol), dim=1)
        # print the generated text
        for i in range(num_return_sequences):
            tokens = xgen[i, :max_length].tolist()
            decoded = enc.decode(tokens)
            print(f"rank {ddp_rank} sample {i}: {decoded}")

    # traning loop
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0
    for micre_step in range (grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        # low-VRAM: the micro batch of B is processed in chunks inside the loop (gradients accumulate across chunks)
        for chunk_idx, (x_c, y_c) in enumerate(zip(x.split(chunk_size), y.split(chunk_size))):
            if ddp:
                model.require_backward_grad_sync = (micre_step == grad_accum_steps - 1) and (chunk_idx == num_chunks - 1) # implementation form andrej karpathy not ideal 
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, loss = model(x_c, y_c)
            loss = loss / (grad_accum_steps * num_chunks) # recovering the normalizer
            loss_accum += loss.detach()
            loss.backward()
    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # determine and set the learning rate for this iteration
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    completed_step = step # this step is now fully done (used by save_on_exit)
    completed_pos = train_loader.current_position
    completed_shard = train_loader.current_shard
    if device == "cuda":
        torch.cuda.synchronize() # wait for the GPU to finish work

    t1 = time.time()
    dt = (t1 - t0) # time difference in seconds
    tokens_processed = train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size
    tokens_per_sec = tokens_processed / dt
    if master_process:
        print(f"step {step:5d} | loss: {loss_accum.item():.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt*1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}")

    # --- resumable checkpoint (model + optimizer + step + data shard + data position) ---
    if master_process and (step % save_every == 0 or last_step):
        save_resume(step, train_loader.current_position, train_loader.current_shard)
        save_weights() # clean shareable model (log/catGPT/), always matches latest.pt
        saved_step = step

if ddp:
    destroy_process_group()
