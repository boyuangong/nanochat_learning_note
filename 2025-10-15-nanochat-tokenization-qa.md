# NanoChat Tokenization & Dataloader Q&A
## Session Date: October 15, 2025

---

## Q1: Explain speedrun.sh

**A:** Complete pipeline for training a ChatGPT-like model from scratch in ~4 hours on 8×H100 GPUs (~$100). Pipeline stages:

1. **Environment Setup (lines 14-28)**
   - Sets up Python venv using `uv`
   - Creates artifact directory at `~/.cache/nanochat`

2. **Tokenizer Training (lines 49-71)**
   - Installs Rust/Cargo
   - Builds custom `rustbpe` tokenizer
   - Downloads first ~2B characters (8 shards @ ~100MB each)
   - Trains tokenizer with vocab size 65,536
   - Downloads remaining 240 shards in background (~24GB total)

3. **Base Model Pretraining (lines 73-99)**
   - Downloads evaluation bundle for CORE metrics
   - Trains d20 model (561M parameters) following Chinchilla scaling laws
   - Uses 11.2B tokens (~54B characters across 240 shards)
   - Evaluates on train/val data and CORE tasks

4. **Midtraining (lines 101-106)**
   - Teaches model conversation tokens, tool use, and multiple choice
   - Evaluates chat capabilities

5. **Supervised Finetuning (lines 108-113)**
   - Domain adaptation for conversational format
   - Re-evaluates to measure improvement

6. **Optional RL (lines 121-128)**
   - Reinforcement learning on GSM8K (math problems)
   - Currently commented out

7. **Report Generation (line 133)**
   - Compiles markdown reports from all stages

The script can be run with optional wandb logging by setting `WANDB_RUN` environment variable.

---

## Q2: Which file trains the tokenizer?

**A:** The tokenizer is trained in **`scripts/tok_train.py`** (line 69 of speedrun.sh):

```bash
python -m scripts.tok_train --max_chars=2000000000
```

This trains the tokenizer on ~2B characters of data with a vocab size of 65,536.

---

## Q3: Explain scripts/tok_train.py

**A:** Trains BPE tokenizer (GPT-4 style) using custom Rust implementation.

### Key Components

**Arguments (lines 16-23)**
- `max_chars`: Training data limit (default 10B, speedrun uses 2B)
- `doc_cap`: Max chars per document (10K to prevent overfitting on long docs)
- `vocab_size`: 65,536 tokens (2^16)

**Text Iterator (lines 28-44)**
- Streams training data from parquet files
- Crops each document to `doc_cap` length
- Stops after `max_chars` total characters

**Training (lines 48-52)**
- Calls `RustBPETokenizer.train_from_iterator()` with text stream
- Measures and reports training time

**Saving (lines 56-58)**
- Saves tokenizer to `~/.cache/nanochat/tokenizer/`

**Sanity Check (lines 62-69)**
- Encodes/decodes test text with special characters and Unicode
- Asserts perfect round-trip

**Token Bytes Mapping (lines 72-91)**
- Creates lookup table: token_id → UTF-8 byte count
- Special tokens get 0 bytes
- Used for calculating **bits per byte** metric (vocabulary-agnostic loss)
- Saved as `token_bytes.pt`

**Reporting (lines 94-106)**
- Logs training stats (time, special tokens, byte statistics)
- Written to markdown report

The bits-per-byte metric (line 75) is important because it normalizes loss across different tokenizer vocab sizes, making results comparable.

---

## Q4: What is BPE?

**A:** BPE stands for **Byte Pair Encoding** - a tokenization algorithm that breaks text into subword units.

### How BPE Works

1. **Start with bytes**: Initialize vocabulary with all 256 possible bytes (characters)
2. **Find frequent pairs**: Count all adjacent byte/token pairs in the training data
3. **Merge most frequent**: Combine the most frequent pair into a new token
4. **Repeat**: Keep merging until reaching target vocab size (65,536 here)

### Example

```
Training data: "low lower lowest"

Initial: ['l','o','w',' ','l','o','w','e','r',' ','l','o','w','e','s','t']
Most frequent pair: 'l'+'o' → merge into 'lo'
Next: 'lo'+'w' → merge into 'low'
Next: 'low'+'e' → merge into 'lowe'
... and so on
```

After training, "lower" might tokenize as: `["low", "er"]` instead of 5 separate characters.

### Why Use BPE?

- **Flexible**: Handles any text (including rare words, typos, code)
- **Efficient**: Common words = 1 token, rare words = multiple subwords
- **No unknowns**: Falls back to bytes for unseen characters (line 63: `byte_fallback=True`)

### In This Code

**Training** (nanochat/tokenizer.py:169):
```python
tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
```

The `SPLIT_PATTERN` regex pre-splits text before BPE (GPT-4 style), so BPE merges happen within chunks like `"apple"` or `"123"`, not across word boundaries.

---

## Q5: RustBPETokenizer Deep Dive

**A:** Hybrid tokenizer combining Rust (training) + tiktoken (inference).

### Architecture

**Two-stage design**:

1. **Training phase** → Uses `rustbpe` (Rust library)
   - Fast, compiled code for BPE training
   - Built with `maturin` (speedrun.sh:56)

2. **Inference phase** → Uses `tiktoken` (OpenAI's C++ library)
   - Highly optimized for encoding/decoding
   - Used by GPT-4 in production

**Why this hybrid approach?**
- Training happens once, needs flexibility → Rust
- Inference happens millions of times, needs speed → tiktoken
- Best of both worlds

### Training Process (lines 163-182)

**Step 1: Train with rustbpe**
```python
tokenizer = rustbpe.Tokenizer()
vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)
tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
```

Trains on 65,536 - 8 = 65,528 regular tokens, leaving room for 8 special tokens.

**Step 2: Extract mergeable ranks**
```python
mergeable_ranks_list = tokenizer.get_mergeable_ranks()
mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}
```

This is the **core BPE data structure**: a mapping from token bytes → merge priority.

Example:
```python
{
    b'a': 0,      # byte 'a' (base token)
    b'th': 256,   # 'th' was the 256th merge
    b'the': 512,  # 'the' was the 512th merge
}
```

**Step 3: Add special tokens**
```python
tokens_offset = len(mergeable_ranks)
special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}
```

Maps special tokens to IDs 65528-65535 (outside regular vocab).

**Step 4: Create tiktoken Encoding**
```python
enc = tiktoken.Encoding(
    name="rustbpe",
    pat_str=pattern,
    mergeable_ranks=mergeable_ranks,
    special_tokens=special_tokens,
)
```

Now we have a tiktoken encoder that behaves identically to the trained rustbpe tokenizer.

### Encoding

**Single string**:
```python
ids = self.enc.encode_ordinary(text)
```

**Batch of strings**:
```python
ids = self.enc.encode_ordinary_batch(text, num_threads=8)
```

Uses **8 threads** for parallel encoding - important for data preprocessing speed.

### render_conversation() - The Key Method (lines 258-342)

This converts chat conversations into training data:

**Input**: A conversation dict
```python
{
    "messages": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"}
    ]
}
```

**Output**: `(ids, mask)` tuples
- `ids`: Token IDs of the entire conversation
- `mask`: 0/1 array marking which tokens to train on

**The mask is crucial**:
```python
def add_tokens(token_ids, mask_val):
    ids.extend(token_ids)
    mask.extend([mask_val] * len(token_ids))
```

- `mask=0`: Don't compute loss (user input, special tokens)
- `mask=1`: Compute loss (assistant responses we want to learn)

**Example tokenization**:
```
<|bos|>          [mask=0]
<|user_start|>   [mask=0]
"Hello"          [mask=0]  ← User input, don't train on this
<|user_end|>     [mask=0]
<|assistant_start|> [mask=0]
"Hi there!"      [mask=1]  ← Assistant output, train on this!
<|assistant_end|> [mask=1]
```

**System message handling** (lines 275-281):
```python
if conversation["messages"][0]["role"] == "system":
    messages[1]["content"] = messages[0]["content"] + "\n\n" + messages[1]["content"]
    messages = messages[1:]
```

System messages get concatenated with the first user message (no separate token type).

**Tool use support**:

Assistant can invoke Python:
```python
elif part["type"] == "python":
    add_tokens(python_start, 1)
    add_tokens(value_ids, 1)
    add_tokens(python_end, 1)
```

Python output is not supervised:
```python
elif part["type"] == "python_output":
    add_tokens(output_start, 0)
    add_tokens(value_ids, 0)
    add_tokens(output_end, 0)
```

Because at inference time, the **real Python interpreter** provides the output, not the model.

### render_for_completion() - RL Mode (lines 356-374)

Used during Reinforcement Learning:

```python
messages.pop()
ids, mask = self.render_conversation(conversation)
ids.append(assistant_start)
```

Prepares the conversation for the model to **generate** the assistant's response (instead of training on a fixed response).

### Key Design Decisions

1. **Hybrid Rust+tiktoken**: Fast training + fast inference
2. **Selective masking**: Only train on assistant outputs
3. **Tool use built-in**: Python REPL support from the start
4. **System messages as prefix**: No separate token type needed
5. **Byte fallback**: Can handle any Unicode

This tokenizer is production-ready and mirrors OpenAI's GPT-4 tokenization strategy.

---

## Q6: Explain nanochat/dataloader.py

**A:** This is a **streaming dataloader** for pretraining - it efficiently feeds tokenized text batches to the model.

### Function Signature

```python
def tokenizing_distributed_data_loader(B, T, split, tokenizer_threads=4, tokenizer_batch_size=128):
```

- `B`: Batch size (e.g., 64)
- `T`: Sequence length (e.g., 1024 tokens)
- `split`: "train" or "val"
- Yields infinite stream of `(inputs, targets)` batches

### Key Design: Streaming Architecture

**Problem**: Can't load entire dataset into memory (24GB+ of text)

**Solution**: Stream documents → tokenize on-the-fly → yield batches

### Data Flow

**1. Document Batches (lines 22-29)**

```python
def document_batches():
    while True:
        for batch in parquets_iter_batched(split=split, start=ddp_rank, step=ddp_world_size):
            for i in range(0, len(batch), tokenizer_batch_size):
                yield batch[i:i+tokenizer_batch_size]
```

- Infinite loop over parquet files
- **DDP-aware**: Each GPU reads different shards (`start=ddp_rank, step=ddp_world_size`)
- Chunks large batches into smaller tokenizer batches (128 docs at a time)

**2. Token Buffer (lines 18, 34-39)**

```python
token_buffer = deque()

while len(token_buffer) < needed_tokens:
    doc_batch = next(batches)
    token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
    for tokens in token_lists:
        token_buffer.extend(tokens)
```

- **Deque** acts as token stream: push right, pop left
- Keeps filling until we have enough tokens (B×T + 1)
- Each doc gets `<|bos|>` token prepended
- **Parallel tokenization**: Uses 4 threads

**3. Batch Assembly (lines 40-48)**

```python
for i in range(needed_tokens):
    scratch[i] = token_buffer.popleft()

inputs_cpu = scratch[:-1]
targets_cpu = scratch[1:]

inputs = inputs_cpu.view(B, T).to(device="cuda", non_blocking=True)
targets = targets_cpu.view(B, T).to(device="cuda", non_blocking=True)
```

**The +1 trick** (line 13):
- Need B×T inputs and B×T targets
- But targets are shifted by 1 position
- So grab B×T+1 tokens total, then slice differently

**Example** with B=2, T=3:
```
scratch = [100, 101, 102, 103, 104, 105, 106]

inputs  = [100, 101, 102, 103, 104, 105]
targets = [101, 102, 103, 104, 105, 106]

Reshaped:
inputs  = [[100, 101, 102],
           [103, 104, 105]]

targets = [[101, 102, 103],
           [104, 105, 106]]
```

Model predicts: "given token 100, predict 101", "given 101, predict 102", etc.

### Performance Optimizations

1. **Pin memory** (line 19): `pin_memory=True` enables fast CPU→GPU transfers
2. **Non-blocking transfer** (line 47): GPU transfer happens async while CPU prepares next batch
3. **Parallel tokenization** (line 36): 4 threads encoding simultaneously
4. **Deque for tokens**: O(1) append/pop operations
5. **DDP-aware sharding**: Each GPU reads different data

### Why This Works

**Document boundaries don't matter** - tokens just flow continuously across document boundaries. The model sees:

```
<|bos|> doc1 tokens... <|bos|> doc2 tokens... <|bos|> doc3 tokens...
```

This is fine for pretraining (language modeling). Documents are just separated by `<|bos|>` tokens.

This is a production-grade streaming dataloader with minimal memory overhead.

---

## Summary

This session covered the complete tokenization pipeline in nanochat:

1. **Pipeline**: speedrun.sh orchestrates the entire training process
2. **Training**: tok_train.py trains a 65K vocab BPE tokenizer on 2B chars
3. **Algorithm**: BPE merges frequent byte pairs into tokens
4. **Implementation**: RustBPETokenizer uses Rust for training, tiktoken for inference
5. **Conversation**: render_conversation() with selective masking for chat finetuning
6. **Data Loading**: Streaming dataloader with DDP support and async GPU transfers

The design prioritizes speed (Rust/C++), memory efficiency (streaming), and production readiness (GPT-4 style tokenization).
