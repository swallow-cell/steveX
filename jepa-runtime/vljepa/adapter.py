"""Load open-vljepa ``best.pt`` predictor / y_encoder weights.

The checkpoint stores ``{"model_state_dict", "config", "epoch", "loss"}`` and
excludes ``x_encoder.model.*``.  Predictor keys are prefixed ``predictor.`` and
Y-Encoder keys ``y_encoder.``; both match this package's parameter names once
stripped.
"""
from __future__ import annotations

import torch

from .predictor import Predictor, llama_1b_config


def read_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=True)


def _state_for(payload, prefix):
    return {key[len(prefix):]: value for key, value in payload.items() if key.startswith(prefix)}


def load_predictor(checkpoint_path, llama_config=None, n_keep_layers=8,
                   vis_dim=1024, proj_dim=1536, device="cpu"):
    """Build a Predictor and load the checkpoint's ``predictor.*`` tensors."""
    checkpoint = read_checkpoint(checkpoint_path)
    payload = checkpoint.get("model_state_dict", checkpoint)
    state = _state_for(payload, "predictor.")
    if not state:
        raise ValueError("checkpoint has no predictor.* tensors")
    model = Predictor(llama_config=llama_config or llama_1b_config(),
                      n_keep_layers=n_keep_layers, vis_dim=vis_dim, proj_dim=proj_dim)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"predictor adapter mismatch: {len(missing)} missing, {len(unexpected)} unexpected")
    return model.to(device).eval(), checkpoint


def load_y_encoder(checkpoint_path, config_dir, proj_dim=1536, device="cpu"):
    """Build a YEncoder from ``config_dir`` and load ``y_encoder.*`` tensors."""
    from transformers import AutoConfig

    from .y_encoder import YEncoder

    checkpoint = read_checkpoint(checkpoint_path)
    payload = checkpoint.get("model_state_dict", checkpoint)
    state = _state_for(payload, "y_encoder.")
    if not state:
        raise ValueError("checkpoint has no y_encoder.* tensors")
    config = AutoConfig.from_pretrained(config_dir)
    model = YEncoder(config, proj_dim=proj_dim)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"y_encoder adapter mismatch: {len(missing)} missing, {len(unexpected)} unexpected")
    return model.to(device).eval(), checkpoint
