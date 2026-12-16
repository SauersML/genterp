"""KV-cached decoding for rollouts.

A forward pass over the whole prefix for every sampled event costs O(N²) each
time. :func:`decode_init` runs the prefix once and keeps the rotated keys and
values of every layer; :func:`decode_step` adds one event per chain and attends
to the cache in O(N). Both use the parameters of the trained model, and
``tests/test_decode.py`` compares them with the training forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from genterp.modeling import Block, Genterp, _length_list


@dataclass
class DecodeCache:
    """Keys and values per layer, each (B, n_heads, T_cached, head_dim).

    ``valid_length`` (B,) counts the valid positions of each row, static prefix
    included. Attention ignores everything after them.
    """

    k: list[torch.Tensor]
    v: list[torch.Tensor]
    valid_length: torch.Tensor


def _insert_new_kv(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    insert_pos: torch.Tensor,
    advance_mask: torch.Tensor,
    *,
    grow_cache: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if grow_cache:
        pad_shape = (*cache_k.shape[:2], 1, cache_k.shape[3])
        cache_k = torch.cat([cache_k, cache_k.new_zeros(pad_shape)], dim=2)
        cache_v = torch.cat([cache_v, cache_v.new_zeros(pad_shape)], dim=2)
    else:
        cache_k = cache_k.clone()
        cache_v = cache_v.clone()

    rows = torch.arange(cache_k.shape[0], device=cache_k.device)[advance_mask]
    if rows.numel() == 0:
        return cache_k, cache_v
    cols = insert_pos[advance_mask]
    cache_k[rows, :, cols, :] = k_new[advance_mask, :, 0, :]
    cache_v[rows, :, cols, :] = v_new[advance_mask, :, 0, :]
    return cache_k, cache_v


@torch.no_grad()
def decode_init(model: Genterp, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, DecodeCache]:
    """Run the prefix as ``Genterp.forward`` does, keeping the keys and values.

    Returns the hidden state (B, dim) of each row's last event, and the cache.
    """
    static_atoms = batch["static_atoms"]
    static_pad = batch["static_pad"]
    sex = batch["sex"]
    event_atoms = batch["event_atoms"]
    event_ages = batch["event_ages"]
    event_pad = batch["event_pad"]
    target_atoms = batch["target_atoms"]
    event_values = batch["event_values"]
    length = batch.get("length")
    if length is None:
        length = (~event_pad).sum(dim=1)

    B = static_atoms.shape[0]
    T = event_ages.shape[1]
    K = model.cfg.k_static_summary
    device = event_ages.device

    sex_context = model.sex_embedding(sex.long()).unsqueeze(1)
    static_context = torch.cat([sex_context, model.embed(static_atoms)], dim=1)
    static_context_pad = F.pad(static_pad, (1, 0), value=False)
    summary = model.static_encoder(static_context, static_context_pad)
    events = model.embed(event_atoms)
    events = model.value_mod(events, target_atoms, event_values)
    x = torch.cat([summary, events], dim=1)

    is_static = torch.arange(K + T, device=device).lt(K).expand(B, -1)
    ages_full = F.pad(event_ages, (K, 0), value=0.0)
    angles = model.rope.angles(ages_full, is_static)
    event_lengths = _length_list(event_pad, length)

    cached_k, cached_v = [], []
    for blk in model.blocks:
        q, k, v = blk.attn._qkv_rope(blk.norm1(x), angles)
        attn_out = blk.attn._packed_prefix_causal_attention(q, k, v, K, event_pad, event_lengths)
        x = x + blk.attn._project_out(attn_out)
        x = x + blk.mlp(blk.norm2(x))
        cached_k.append(k.transpose(1, 2).contiguous())
        cached_v.append(v.transpose(1, 2).contiguous())

    hidden = model.norm(x[:, K:])
    safe_idx = (length.clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, hidden.shape[-1])
    h_last = hidden.gather(1, safe_idx).squeeze(1)

    return h_last, DecodeCache(cached_k, cached_v, (length + K).to(device=device, dtype=torch.long))


@torch.no_grad()
def _block_decode_step(
    blk: Block,
    x: torch.Tensor,
    angles: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    insert_pos: torch.Tensor,
    advance_mask: torch.Tensor,
    keep: torch.Tensor,
    grow_cache: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One block for one new token (B, 1, dim). Returns (out, new_k, new_v)."""
    q, k, v = (t.transpose(1, 2) for t in blk.attn._qkv_rope(blk.norm1(x), angles))
    cache_k, cache_v = _insert_new_kv(cache_k, cache_v, k, v, insert_pos, advance_mask, grow_cache=grow_cache)
    attn = F.scaled_dot_product_attention(q, cache_k, cache_v, attn_mask=keep)
    x = x + blk.attn._project_out(attn.transpose(1, 2))
    return x + blk.mlp(blk.norm2(x)), cache_k, cache_v


@torch.no_grad()
def decode_step(
    model: Genterp,
    cache: DecodeCache,
    new_atom: torch.Tensor,
    new_age_days: torch.Tensor,
    advance_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extend each chain by one event, in place, and return its hidden state (B, dim).

    ``new_atom`` (B,) and ``new_age_days`` (B,) are the sampled event. Chains
    where ``advance_mask`` is False are finished: their cache keeps its length
    and their output has no meaning.
    """
    device = new_atom.device
    B = int(new_atom.shape[0])

    if advance_mask is None:
        advance_mask = torch.ones(B, dtype=torch.bool, device=device)

    # Sampled events have no value, and the modulator leaves NaN values alone.
    new_atom_2d = new_atom.unsqueeze(1)
    new_value_nan = torch.full((B, 1), float("nan"), device=device, dtype=torch.float32)
    x = model.value_mod(model.embed(new_atom_2d), new_atom_2d, new_value_nan)

    is_static_new = torch.zeros(B, 1, dtype=torch.bool, device=device)
    angles = model.rope.angles(new_age_days.unsqueeze(1), is_static_new)

    # The new entry goes into each row's first free slot; the cache grows only
    # when a live row has none.
    cached_T = cache.k[0].shape[2]
    grow_cache = bool((advance_mask & (cache.valid_length >= cached_T)).any().item())
    post_append_T = cached_T + int(grow_cache)
    insert_pos = cache.valid_length.clamp(max=post_append_T - 1)
    post_valid_length = cache.valid_length + advance_mask.to(cache.valid_length.dtype)
    keep = torch.arange(post_append_T, device=device) < post_valid_length.view(-1, 1, 1, 1)

    for layer_idx, blk in enumerate(model.blocks):
        x, cache.k[layer_idx], cache.v[layer_idx] = _block_decode_step(
            blk,
            x,
            angles,
            cache.k[layer_idx],
            cache.v[layer_idx],
            insert_pos,
            advance_mask,
            keep,
            grow_cache,
        )

    cache.valid_length = post_valid_length

    return model.norm(x[:, 0])
