"""VL-JEPA System1: encode(frames, text, state) -> score candidates."""
from __future__ import annotations

import json

import torch

from .backbone import SMALL_WIDTH, VLJEPABackbone
from .heads.score_head import ScoreHead
from .state_encoder import NUMERIC, StateEncoder, tokenize


def action_text(action):
    if not isinstance(action, dict):
        return str(action)
    command = action.get("command") or action.get("skill") or ""
    rest = {key: value for key, value in action.items() if key not in ("command", "skill")}
    return command + " " + json.dumps(rest, sort_keys=True, ensure_ascii=False)


class VLJEPASystem1:
    """Compose the backbone, the token-sequence state adapter and the score head.

    This is the minimal contract the Node side needs; Y-Decoder, action decoder
    and the future head are separate stages added later.
    """

    def __init__(self, width=SMALL_WIDTH, device="cpu"):
        self.width = width
        self.device = device
        self.backbone = VLJEPABackbone(width, device)
        self.state_encoder = StateEncoder(width).to(device)
        self.score_head = ScoreHead(width).to(device)

    def encode(self, frames, instruction, state):
        descriptions, kinds, values = tokenize(state)
        if not descriptions:
            descriptions, kinds, values = ["state empty"], [0], [[0.0] * NUMERIC]
        item_vectors = self.backbone.encode_text(descriptions)
        state_tokens = self.state_encoder(item_vectors, kinds, values)
        query = self.backbone.encode_text([instruction or "unknown task"])
        visual, _ = self.backbone.encode_frames(frames)
        pieces = [query] + ([visual] if visual is not None else []) + [state_tokens]
        sequence = torch.cat(pieces, dim=0)
        mask = torch.ones(len(sequence), dtype=torch.bool)
        return self.backbone.predictor(sequence[None], mask[None])

    def score(self, state, instruction, actions, frames=None):
        with torch.no_grad():
            latent = self.encode(frames, instruction, state)
            rows = []
            for action in actions:
                embedding = self.backbone.encode_text([action_text(action)])
                rows.append({"score": float(self.score_head(latent, embedding).item()),
                             "latent": (latent[0] + embedding[0]).tolist()})
            return rows
