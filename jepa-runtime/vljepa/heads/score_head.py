"""Candidate scoring head: [z_t ; e_action] -> scalar."""
from __future__ import annotations

import torch
from torch import nn


class ScoreHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, latent, action):
        return self.net(torch.cat([latent, action], dim=-1)).squeeze(-1)
