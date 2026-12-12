"""KV cache from scratch for GPT-2.

The attention, the caching and the decoding loop are all written here.
Only the weights (and the plain linear / layer-norm modules that hold them)
come from Hugging Face's GPT-2 checkpoint.

Three ways to decode:
  none     recompute attention over the whole sequence at every step
  full     FullKVCache: store every past key/value
  sliding  SlidingKVCache: keep `n_sink` attention-sink tokens plus the most
           recent `window` tokens (StreamingLLM-style), so memory stays bounded
"""
import time

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------
def attention_mask(qpos, kpos, n_sink=None, window=None):
    """Boolean mask (True = may attend), shape (len(qpos), len(kpos)).

    Causal, and if `window` is given, a query at position q may only see keys
    at position k with k < n_sink (sinks) or q - k < window (recent tokens).
    """
    q = qpos[:, None]
    k = kpos[None, :]
    mask = k <= q
    if window is not None:
        mask &= (k < (n_sink or 0)) | (q - k < window)
    return mask


# --------------------------------------------------------------------------
# Caches
# --------------------------------------------------------------------------
class FullKVCache:
    """Keeps every key and value. Memory grows linearly with the sequence."""

    def __init__(self):
        self.k, self.v, self.pos = {}, {}, {}

    def update(self, layer, k, v, pos):
        """Append new keys/values (B, H, T, D) for `layer`.

        Returns the keys, values and positions the new queries attend over.
        """
        if layer in self.k:
            k = torch.cat([self.k[layer], k], dim=2)
            v = torch.cat([self.v[layer], v], dim=2)
            pos = torch.cat([self.pos[layer], pos])
        self.k[layer], self.v[layer], self.pos[layer] = k, v, pos
        return k, v, pos

    def mask(self, qpos, kpos):
        # One new query sees every cached key: no mask needed.
        if len(qpos) == 1:
            return None
        return attention_mask(qpos, kpos)

    def num_tokens(self):
        return self.k[0].shape[2] if self.k else 0

    def nbytes(self):
        return sum(t.numel() * t.element_size()
                   for d in (self.k, self.v) for t in d.values())


class SlidingKVCache(FullKVCache):
    """Attention sinks + sliding window.

    Stores at most `n_sink + window` tokens per layer: the first `n_sink`
    tokens of the sequence (which soak up attention mass and keep the model
    stable) and the most recent `window` tokens. Older tokens are evicted.
    """

    def __init__(self, n_sink=4, window=124):
        super().__init__()
        self.n_sink, self.window = n_sink, window

    def update(self, layer, k, v, pos):
        k, v, pos = super().update(layer, k, v, pos)
        # Evict for the next step. Positions are contiguous and sorted, so
        # slicing keeps exactly the sinks and the last `window` tokens without
        # a GPU sync. The current step still attends over the untrimmed set.
        n = k.shape[2]
        if n > self.n_sink + self.window:
            s, w = self.n_sink, self.window
            self.k[layer] = torch.cat([k[:, :, :s], k[:, :, n - w:]], dim=2)
            self.v[layer] = torch.cat([v[:, :, :s], v[:, :, n - w:]], dim=2)
            self.pos[layer] = torch.cat([pos[:s], pos[n - w:]])
        return k, v, pos

    def mask(self, qpos, kpos):
        return attention_mask(qpos, kpos, self.n_sink, self.window)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class GPT2:
    """GPT-2 forward pass written by hand, with pluggable KV caches."""

    def __init__(self, hf_model):
        hf_model.eval()
        self.hf = hf_model
        cfg = hf_model.config
        t = hf_model.transformer
        self.n_head = cfg.n_head
        self.d = cfg.n_embd
        self.hd = cfg.n_embd // cfg.n_head
        self.n_positions = cfg.n_positions
        self.wte, self.wpe = t.wte.weight, t.wpe.weight
        self.blocks, self.ln_f = t.h, t.ln_f
        self.device = self.wte.device

    def to_double(self):
        """A float64 copy, for exact equivalence tests."""
        import copy
        return GPT2(copy.deepcopy(self.hf).double())

    @torch.no_grad()
    def __call__(self, idx, cache=None, start_pos=0, n_sink=None, window=None):
        """Logits for tokens `idx` (B, T) that sit at positions start_pos...

        With a cache, keys/values are read from and written to it.
        Without one, attention is causal, optionally restricted to
        sinks + window (used to check the sliding cache and for perplexity).
        """
        B, T = idx.shape
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.wte[idx] + self.wpe[pos]

        mask = None
        if cache is None and window is not None:
            mask = attention_mask(pos, pos, n_sink, window)

        for i, blk in enumerate(self.blocks):
            h = blk.ln_1(x)
            q, k, v = blk.attn.c_attn(h).split(self.d, dim=2)
            q, k, v = (t.view(B, T, self.n_head, self.hd).transpose(1, 2)
                       for t in (q, k, v))
            if cache is not None:
                k, v, kpos = cache.update(i, k, v, pos)
                m = cache.mask(pos, kpos)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
            elif mask is not None:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).reshape(B, T, self.d)
            x = x + blk.attn.c_proj(y)
            h = blk.ln_2(x)
            x = x + blk.mlp.c_proj(F.gelu(blk.mlp.c_fc(h), approximate="tanh"))

        x = self.ln_f(x)
        return x @ self.wte.T


def load_gpt2(name="gpt2", device=None):
    """Load GPT-2 weights. name="tiny" builds a small random GPT-2 (no download)."""
    from transformers import GPT2Config, GPT2LMHeadModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if name == "tiny":
        torch.manual_seed(0)
        hf = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=4, n_embd=64,
                                        n_positions=1024))
    else:
        hf = GPT2LMHeadModel.from_pretrained(name)
    return GPT2(hf.to(device).float())


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------
def make_cache(mode, n_sink=4, window=124):
    if mode == "none":
        return None
    if mode == "full":
        return FullKVCache()
    if mode == "sliding":
        return SlidingKVCache(n_sink, window)
    raise ValueError(mode)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, idx, n_new, mode="full", n_sink=4, window=124):
    """Greedy decoding. Returns (tokens (B, T+n_new), stats).

    stats: ttft_s (prefill + first token), step_s (one entry per later
    token), cache_mib (KV cache size after each token).
    """
    dev = model.device
    cache = make_cache(mode, n_sink, window)
    step_s, cache_mib = [], []

    _sync(dev)
    t0 = time.perf_counter()
    logits = model(idx, cache=cache)[:, -1]
    nxt = logits.argmax(-1, keepdim=True)
    _sync(dev)
    ttft = time.perf_counter() - t0
    out = torch.cat([idx, nxt], dim=1)
    cache_mib.append(cache.nbytes() / 2**20 if cache else 0.0)

    for _ in range(n_new - 1):
        t0 = time.perf_counter()
        if cache is None:
            logits = model(out)[:, -1]
        else:
            logits = model(nxt, cache=cache, start_pos=out.shape[1] - 1)[:, -1]
        nxt = logits.argmax(-1, keepdim=True)
        _sync(dev)
        step_s.append(time.perf_counter() - t0)
        out = torch.cat([out, nxt], dim=1)
        cache_mib.append(cache.nbytes() / 2**20 if cache else 0.0)

    return out, {"ttft_s": ttft, "step_s": step_s, "cache_mib": cache_mib}


@torch.no_grad()
def perplexity(model, ids, n_sink=None, window=None):
    """Perplexity of `ids` (1, T), optionally with sinks + window attention.

    Masked attention is provably the same computation as decoding token by
    token through SlidingKVCache (see test_kv_cache.py), and far faster.
    """
    logits = model(ids, n_sink=n_sink, window=window)
    nll = F.cross_entropy(logits[0, :-1].float(), ids[0, 1:])
    return nll.exp().item()
