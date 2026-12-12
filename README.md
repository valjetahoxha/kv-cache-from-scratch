# KV Cache from Scratch

A key–value (KV) cache for transformer decoding, implemented from scratch in PyTorch and benchmarked on GPT-2. It compares three modes:

- **No cache:** recompute attention over the whole sequence at every step
- **Full KV cache:** store past keys/values and attend over all of them
- **Sliding window + attention sinks:** keep the first 4 tokens ("sinks") plus a rolling window of the most recent 124, so memory stays bounded

## Results

Tesla T4, PyTorch 2.14, `gpt2` (float32), 32-token prompt, 512 generated tokens.

| Mode | Time to first token (ms) | Decode tok/s | Step latency, last 64 tokens (ms) | Final KV cache (MiB) |
|---|---|---|---|---|
| No cache | 6.6 | 41.4 | 40.24 | 0.0 |
| Full KV cache | 5.5 | 202.0 | 5.09 | 38.2 |
| Sliding window + sinks | 5.6 | 198.3 | 4.93 | 9.0 |

- The full KV cache decodes **4.9× faster** than no cache, and its greedy output is **token-for-token identical**.
- The sliding cache uses **4.2× less KV memory** than the full cache, at almost the same speed.

### Per-token latency
Without a cache, each step costs more as the sequence grows. With a cache, the cost per step stays flat.

![Per-token latency](results/latency_per_token.png)

### KV cache memory

![KV cache memory](results/cache_memory.png)

### Quality vs. cache budget
A sliding window without sink tokens makes perplexity blow up at small budgets. Keeping 4 sink tokens keeps it close to full attention, which matches the attention-sink finding from StreamingLLM.

![Perplexity vs. cache budget](results/ppl_vs_budget.png)

## Correctness tests

Speed numbers only mean something if the cached model computes the same thing as the uncached one. The test suite checks that:

- the full cache matches no-cache attention
- the sliding cache matches equivalently masked attention, with and without sinks
- generation produces the same tokens with and without the cache

## Code

| File | What it does |
|---|---|
| `kv_cache.py` | GPT-2 forward pass written by hand (attention, masking, decoding loop), `FullKVCache`, `SlidingKVCache`, greedy `generate` with per-token timing, `perplexity` |
| `test_kv_cache.py` | The 4 correctness tests above |
| `benchmark.py` | Speed, memory and perplexity study; writes `results/RESULTS.md` and the charts |
| `kv_cache_colab.ipynb` | Runs everything on a free Colab GPU |

Only the weights come from Hugging Face. The forward pass matches Hugging Face's GPT-2 logits to within about 1e-6.

How the caches work:
- **Full cache:** a preallocated buffer per layer that doubles when it fills, so a decode step writes one slot instead of re-concatenating the whole cache.
- **Sliding cache:** a fixed-size ring buffer of `n_sink + window` slots. Once it's full, each new token overwrites the oldest recent token. There's no copying and no attention mask, because every stored key is one the new query is allowed to see. Slot order doesn't matter: attention is a weighted sum over a set, and GPT-2's learned absolute positions are already added to the embeddings. For the same reason, tokens keep their original positions and runs are limited to GPT-2's 1024-token context.

The cache-equivalence tests run in float64 so they catch real bugs exactly. In float32, the cached and uncached paths differ by about 1e-4 in logits that are in the hundreds, from kernel rounding alone. The generation test runs in float32.

## Run it

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/valjetahoxha/kv-cache-from-scratch/blob/main/kv_cache_colab.ipynb)

Choose a **T4 GPU** runtime and run the cells in order. Locally:

```bash
pip install -r requirements.txt
python test_kv_cache.py
python benchmark.py --text-file your_text.txt
```

`python test_kv_cache.py --tiny` runs the tests on a small random GPT-2 with no download.
