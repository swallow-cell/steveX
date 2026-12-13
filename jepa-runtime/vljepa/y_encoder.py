"""Open-VLJEPA Y-Encoder: EmbeddingGemma + masked mean pool + projector."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class YEncoder(nn.Module):
    def __init__(self, config, proj_dim=1536):
        super().__init__()
        self.model = AutoModel.from_config(config)
        self.hidden_size = config.hidden_size
        self.projector = nn.Linear(self.hidden_size, proj_dim)

    def forward(self, input_ids, attention_mask=None):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)
        return self.projector(pooled)
