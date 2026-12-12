"""Correctness tests: the caches must compute exactly what attention computes.

The equivalence tests run in float64, so any real bug shows up while
float32 rounding differences between attention kernels do not. GPT-2's
logits are in the hundreds, and in float32 the cached and uncached paths
differ by about 1e-4 from rounding alone. The generation test runs in
float32, the precision the benchmark uses.

Run:  python test_kv_cache.py          (real GPT-2 weights)
      python test_kv_cache.py --tiny   (small random GPT-2, no download)
"""
import sys

import torch

from kv_cache import FullKVCache, SlidingKVCache, generate, load_gpt2

ATOL = 1e-6  # float64


def decode_one_by_one(model, ids, cache):
    """Feed a short prefix, then one token at a time; collect all logits."""
    prefix = 8
    logits = [model(ids[:, :prefix], cache=cache)]
    for t in range(prefix, ids.shape[1]):
        logits.append(model(ids[:, t:t + 1], cache=cache, start_pos=t))
    return torch.cat(logits, dim=1)


def check(name, a, b):
    err = (a - b).abs().max().item()
    assert err < ATOL, f"{name}: max abs diff {err:.2e}"


def test_full_cache_matches_no_cache(model, ids):
    ref = model(ids)
    got = decode_one_by_one(model, ids, FullKVCache())
    check("full cache", got, ref)


def test_sliding_cache_matches_masked_attention(model, ids):
    n_sink, window = 4, 16
    ref = model(ids, n_sink=n_sink, window=window)
    cache = SlidingKVCache(n_sink, window)
    got = decode_one_by_one(model, ids, cache)
    check("sliding cache", got, ref)
    assert cache.num_tokens() == n_sink + window, "cache did not evict"


def test_sliding_cache_without_sinks(model, ids):
    window = 20
    ref = model(ids, n_sink=0, window=window)
    cache = SlidingKVCache(0, window)
    got = decode_one_by_one(model, ids, cache)
    check("sliding cache, no sinks", got, ref)
    assert cache.num_tokens() == window, "cache did not evict"


def test_generate_same_tokens_with_and_without_cache(model, ids):
    prompt = ids[:, :16]
    a, _ = generate(model, prompt, 48, mode="none")
    b, _ = generate(model, prompt, 48, mode="full")
    assert torch.equal(a, b), "greedy tokens differ with the cache"


def main():
    torch.manual_seed(0)
    model = load_gpt2("tiny" if "--tiny" in sys.argv else "gpt2")
    model64 = model.to_double()
    ids = torch.randint(0, 50257, (1, 96), device=model.device)
    tests = [test_full_cache_matches_no_cache,
             test_sliding_cache_matches_masked_attention,
             test_sliding_cache_without_sinks,
             test_generate_same_tokens_with_and_without_cache]
    failed = 0
    for t in tests:
        m = model if t is test_generate_same_tokens_with_and_without_cache else model64
        try:
            t(m, ids)
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print()
    if failed:
        print(f"{failed} of {len(tests)} tests failed.")
        sys.exit(1)
    print(f"All {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
