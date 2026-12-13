"""Open-VLJEPA predictor: last N Llama layers + vis_proj + out_proj, non-causal.

Mirrors ``openvljepa/models/predictor.py`` but builds the Llama stack from a
config instead of ``from_pretrained``, so the released checkpoint can be loaded
without the gated ``meta-llama/Llama-3.2-1B`` repository.

Parameter names match the checkpoint after stripping the ``predictor.`` prefix:
``embed_tokens``, ``layers.{0..N-1}``, ``norm``, ``vis_proj``, ``out_proj``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM


def llama_1b_config():
    """Dimensions of meta-llama/Llama-3.2-1B."""
    return LlamaConfig(
        hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
        num_attention_heads=16, num_key_value_heads=4, head_dim=128,
        vocab_size=128256, max_position_embeddings=131072, rope_theta=500000.0,
        rms_norm_eps=1e-5, hidden_act="silu", tie_word_embeddings=True,
        bos_token_id=128000, eos_token_id=128001,
    )


class Predictor(nn.Module):
    """V-JEPA2 visual embeddings + query tokens -> 1536-D predicted embedding."""

    def __init__(self, llama_config=None, n_keep_layers=8, vis_dim=1024, proj_dim=1536,
                 disable_causal_mask=True):
        super().__init__()
        config = llama_config or llama_1b_config()
        full = LlamaForCausalLM(config)
        base = full.model
        self.hidden_size = base.config.hidden_size
        self.embed_tokens = base.embed_tokens
        self.embed_tokens.requires_grad_(False)
        self.layers = nn.ModuleList(list(base.layers[-n_keep_layers:]))
        self.norm = base.norm
        self.rotary_emb = getattr(base, "rotary_emb", None)
        self.vis_proj = nn.Linear(vis_dim, self.hidden_size)
        self.out_proj = nn.Linear(self.hidden_size, proj_dim)
        self.disable_causal_mask = disable_causal_mask
        # Release the discarded front layers / lm_head.
        base.layers = nn.ModuleList()
        base.embed_tokens = None
        base.norm = None
        if hasattr(base, "rotary_emb"):
            base.rotary_emb = None
        del full

    def forward(self, vis_embeds, query_ids, query_mask):
        batch, tokens, _ = vis_embeds.shape
        visual = self.vis_proj(vis_embeds)
        query = self.embed_tokens(query_ids)
        hidden = torch.cat([visual, query], dim=1)
        length = hidden.shape[1]
        pad = torch.cat([
            torch.ones(batch, tokens, device=hidden.device, dtype=torch.float32),
            query_mask.to(torch.float32),
        ], dim=1)
        if self.disable_causal_mask:
            neg_inf = torch.finfo(hidden.dtype).min
            additive = ((1.0 - pad) * neg_inf).to(hidden.dtype)
            attention = additive[:, None, None, :].expand(batch, 1, length, length).contiguous()
        else:
            neg_inf = torch.finfo(hidden.dtype).min
            causal = torch.triu(torch.full((length, length), neg_inf, dtype=hidden.dtype,
                                           device=hidden.device), diagonal=1)
            additive = ((1.0 - pad) * neg_inf).to(hidden.dtype)
            attention = (causal[None, None, :, :] + additive[:, None, None, :]).contiguous()
        position_ids = torch.arange(length, device=hidden.device).unsqueeze(0).expand(batch, -1)
        position_embeddings = self.rotary_emb(hidden, position_ids) if self.rotary_emb is not None else None
        for layer in self.layers:
            out = layer(hidden, attention_mask=attention, position_ids=position_ids,
                        past_key_values=None, use_cache=False,
                        position_embeddings=position_embeddings)
            hidden = out[0] if isinstance(out, tuple) else out
        hidden = self.norm(hidden)
        weights = pad.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.out_proj(pooled)
