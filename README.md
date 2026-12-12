# KV Cache from Scratch

A key–value (KV) cache for transformer decoding, implemented from scratch in PyTorch and benchmarked on GPT-2. It compares three modes:

- **No cache:** recompute attention over the whole sequence at every step
- **Full KV cache:** store past keys/values and attend over all of them
- **Sliding window + attention sinks:** keep the first 4 tokens ("sinks") plus a rolling window of the most recent 124, so memory stays bounded

## Results

Tesla T4, PyTorch 2.14, `gpt2` (float32), 32-token prompt, 512 generated tokens.

| Mode | Time to first token (ms) | Decode tok/s | Step latency, last 64 tokens (ms) | Final KV cache (MiB) |
|---|---|---|---|---|
| No cache | 7.9 | 46.3 | 35.99 | 0.0 |
| Full KV cache | 9.2 | 115.9 | 9.73 | 38.2 |
| Sliding window + sinks | 14.7 | 145.3 | 6.88 | 9.0 |

- With the full KV cache, decoding is **2.5× faster** than with no cache, and the greedy output is **token-for-token identical**.
- The sliding cache decodes **3.1× faster** than no cache and uses **4.2× less KV memory** than the full cache. Its memory stays flat however long generation runs.
- Decode throughput on a shared Colab T4 varies by about 20% between runs. `benchmark.py` runs each mode 5 times and reports the median.

### Quality vs. cache budget

Perplexity on 1024 tokens of the WikiText-2 test set. With full attention it is **15.93**.

| KV cache budget (tokens) | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| Sliding window, 0 sinks | 22437.0 | 8940.5 | 4066.3 | 1233.8 | 59.7 |
| Sliding window, 4 sinks | 127.7 | 76.5 | 55.5 | 41.0 | 21.1 |

Without sink tokens, evicting the first tokens makes perplexity blow up, by over 1000× at small budgets. Keeping just 4 sinks keeps it within a few times of full attention. This reproduces the attention-sink effect described in StreamingLLM (Xiao et al., 2023).

![Per-token latency](results/latency_per_token.png)
![KV cache memory](results/cache_memory.png)
![Perplexity vs. cache budget](results/ppl_vs_budget.png)

## Correctness tests

Speed numbers only mean something if the cached model computes the same thing as the uncached one. The test suite checks that:

- the full cache matches no-cache attention
- the sliding cache matches equivalently masked attention, with and without sinks
- generation produces the same tokens with and without the cache

The cache-equivalence tests run in float64 so they catch real bugs exactly. In float32, the cached and uncached paths differ by about 1e-4 in logits that are in the hundreds, from kernel rounding alone. The generation test runs in float32.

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

## Run it

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/valjetahoxha/kv-cache-from-scratch/blob/main/kv_cache_colab.ipynb)

Choose a **T4 GPU** runtime and run the cells in order. Locally:

```bash
pip install -r requirements.txt
python test_kv_cache.py
python benchmark.py --text-file your_text.txt
```

`python test_kv_cache.py --tiny` runs the tests on a small random GPT-2 with no download.
