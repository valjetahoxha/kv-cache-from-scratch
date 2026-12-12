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
    """Keeps every key and value. Memory grows linearly with the sequence.

    Keys/values live in a preallocated buffer that doubles when full, so a
    decode step writes one slot instead of copying the whole cache.
    Assumes the sequence starts at position 0.
    """

    def __init__(self):
        self.k, self.v, self.n = {}, {}, {}

    def update(self, layer, k, v, pos):
        """Add new keys/values (B, H, T, D) for `layer`.

        Returns the keys and values the new queries attend over, and their
        positions (None when one query sees every key, so no mask is needed).
        """
        T = k.shape[2]
        n = self.n.get(layer, 0)
        buf = self.k.get(layer)
        if buf is None or n + T > buf.shape[2]:
            cap = max(2 * (n + T), 64)
            nk = k.new_empty(k.shape[0], k.shape[1], cap, k.shape[3])
            nv = torch.empty_like(nk)
            if buf is not None:
                nk[:, :, :n] = buf[:, :, :n]
                nv[:, :, :n] = self.v[layer][:, :, :n]
            self.k[layer], self.v[layer] = nk, nv
        self.k[layer][:, :, n:n + T] = k
        self.v[layer][:, :, n:n + T] = v
        self.n[layer] = n + T
        kpos = None if T == 1 else torch.arange(n + T, device=k.device)
        return self.k[layer][:, :, :n + T], self.v[layer][:, :, :n + T], kpos

    def mask(self, qpos, kpos):
        return None if kpos is None else attention_mask(qpos, kpos)

    def num_tokens(self):
        return self.n.get(0, 0)

    def nbytes(self):
        total = 0
        for layer, buf in self.k.items():
            B, H, _, D = buf.shape
            total += 2 * B * H * self.n[layer] * D * buf.element_size()
        return total


class SlidingKVCache:
    """Attention sinks + sliding window, stored as a ring buffer.

    Keeps the first `n_sink` tokens of the sequence (they soak up attention
    mass and keep the model stable) and the most recent `window` tokens.
    Once the buffer holds n_sink + window tokens, each decode step writes the
    new token over the oldest recent one: no copy and no mask, because every
    stored key is one the new query may see. Slot order doesn't matter:
    attention is a weighted sum over a set, and GPT-2's positions are
    already baked into the token embeddings.
    """

    def __init__(self, n_sink=4, window=124):
        self.n_sink, self.window = n_sink, window
        self.budget = n_sink + window
        self.k, self.v, self.n, self.seen, self.ptr = {}, {}, {}, {}, {}

    def update(self, layer, k, v, pos):
        T = k.shape[2]
        if self.n.get(layer) == self.budget:  # ring buffer is full
            if T != 1:
                raise NotImplementedError("chunked prefill into a full cache")
            slot = self.n_sink + self.ptr[layer]
            self.k[layer][:, :, slot] = k[:, :, 0]
            self.v[layer][:, :, slot] = v[:, :, 0]
            self.ptr[layer] = (self.ptr[layer] + 1) % self.window
            self.seen[layer] += 1
            return self.k[layer], self.v[layer], None

        # Still filling up (or prefilling).
        if layer in self.k:
            k = torch.cat([self.k[layer], k], dim=2)
            v = torch.cat([self.v[layer], v], dim=2)
        total = self.seen.get(layer, 0) + T
        self.seen[layer] = total
        # One new query with at most `budget` keys may see all of them.
        kpos = None if T == 1 else torch.arange(total, device=k.device)
        if total >= self.budget:
            s, w = self.n_sink, self.window
            self.k[layer] = torch.cat([k[:, :, :s], k[:, :, total - w:]], 2)
            self.v[layer] = torch.cat([v[:, :, :s], v[:, :, total - w:]], 2)
            self.n[layer], self.ptr[layer] = self.budget, 0  # oldest at slot s
        else:
            self.k[layer], self.v[layer], self.n[layer] = k, v, total
        return k, v, kpos

    def mask(self, qpos, kpos):
        if kpos is None:
            return None
        return attention_mask(qpos, kpos, self.n_sink, self.window)

    def num_tokens(self):
        return self.n.get(0, 0)

    def nbytes(self):
        return sum(t.numel() * t.element_size()
                   for d in (self.k, self.v) for t in d.values())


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
