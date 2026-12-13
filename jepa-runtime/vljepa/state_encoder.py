"""Token-sequence state adapter for VL-JEPA.

SteveX state is symbolic: inventory counts, a position triple, health, queries
and an action history.  VL-JEPA's Predictor consumes a token sequence, so every
observable field becomes one token with:

* a text description (embedded by the shared text tower),
* a small numeric feature vector,
* a kind id.

The adapter is deliberately independent of the visual backbone so the token
layout can be tested without loading any weights.
"""
from __future__ import annotations

import math

import torch
from torch import nn

KINDS = ("inventory", "position", "health", "query", "history")
NUMERIC = 8


def _scale(value, factor):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(-1.0, min(1.0, number / factor))


def tokenize(state):
    """Return one token per observable field: (descriptions, kinds, values)."""
    descriptions, kinds, values = [], [], []

    def add(kind, text, numbers):
        descriptions.append(text)
        kinds.append(KINDS.index(kind))
        padded = list(numbers)[:NUMERIC]
        values.append(padded + [0.0] * (NUMERIC - len(padded)))

    for key in sorted(state):
        value = state[key]
        if key.startswith("item:"):
            count = max(0.0, float(value))
            add("inventory", f"item {key[5:]}", (_scale(count, 64), _scale(math.log1p(count), 5)))
        elif key in ("x", "y", "z"):
            add("position", f"coordinate {key}", (_scale(value, 256.0),))
        elif key == "health":
            add("health", "health", (_scale(value, 20.0),))
        elif key.startswith("queried:"):
            add("query", f"query {key[8:]}", (_scale(1.0, 1.0),))
    for step, result in enumerate((state.get("history") or [])[-NUMERIC:]):
        skill = result.get("skill", "") if isinstance(result, dict) else ""
        ok = 1.0 if isinstance(result, dict) and result.get("ok") else 0.0
        add("history", f"action {skill}", (_scale(step, NUMERIC), ok))
    return descriptions, kinds, values


class StateEncoder(nn.Module):
    """Add kind and numeric information on top of the item text embeddings."""

    def __init__(self, width):
        super().__init__()
        self.numeric = nn.Linear(NUMERIC, width)
        self.kind = nn.Embedding(len(KINDS), width)

    def forward(self, item_vectors, kinds, values):
        kinds = torch.as_tensor(kinds, dtype=torch.long)
        values = torch.as_tensor(values, dtype=torch.float32)
        return item_vectors + self.numeric(values) + self.kind(kinds)
