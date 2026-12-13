"""VL-JEPA backbone with a runnable fallback.

The real backbone is::

    X-Encoder   facebook/vjepa2-vitl-fpc64-256   (frozen ViT-L)
    Predictor   last 8 layers of Llama-3.2-1B     (bi-directional)
    Y-Encoder   google/embeddinggemma-300m        (frozen text)
    embedding   1536-D shared space

None of those weights ship with SteveX.  Until ``load()`` succeeds, the module
falls back to a deterministic hashing encoder so token shapes, the candidate
protocol and the serve loop can be exercised end to end.  The ready line
reports the active mode as ``vljepa-smoke`` or ``vljepa``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SMALL_WIDTH = 96
EMBEDDING_WIDTH = 1536


def weights_dir():
    return Path(__file__).resolve().parent / "weights"


def weights_available():
    root = weights_dir()
    return (root / "vjepa2").is_dir() and (root / "embeddinggemma").is_dir()


def _hash_vector(text, width):
    values = []
    counter = 0
    while len(values) < width:
        raw = hashlib.blake2s(f"{text.casefold()}#{counter}".encode("utf-8"), digest_size=32).digest()
        values.extend((value / 127.5) - 1.0 for value in raw)
        counter += 1
    return torch.tensor(values[:width], dtype=torch.float32)


def hash_embed(texts, width):
    return torch.stack([F.normalize(_hash_vector(text, width), dim=0) for text in texts])


class Predictor(nn.Module):
    """Pool a multimodal token sequence into the shared embedding space."""

    def __init__(self, width, layers, heads):
        super().__init__()
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, batch_first=True,
                                           norm_first=True, dropout=0)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.proj = nn.Linear(width, width)

    def forward(self, tokens, mask):
        hidden = self.encoder(tokens, src_key_padding_mask=~mask)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.proj(pooled)


class VLJEPABackbone:
    def __init__(self, width, device="cpu"):
        self.width = width
        self.device = device
        self.mode = "smoke"
        self.reason = None
        self.visual = None
        self.text = None
        self.text_tokenizer = None
        small = width == SMALL_WIDTH
        self.predictor = Predictor(width, 2 if small else 8, 4 if small else 8).to(device).eval()

    def load(self):
        """Activate the real towers from ``vljepa/weights/`` if present.

        Layout::

            weights/vjepa2/         facebook/vjepa2-vitl-fpc64-256 snapshot
            weights/embeddinggemma/ google/embeddinggemma-300m snapshot
            weights/open-vljepa.pt  predictor + y_encoder + projections

        Any missing piece keeps the deterministic smoke encoder, which is what
        runs on a cold checkout.  Predictor weights are loaded by
        :func:`vljepa.adapter.load_predictor`; the open-vljepa checkpoint is a
        dict of ``{"model_state_dict", "config", "epoch", "loss"}`` whose
        ``predictor.*`` tensors match :class:`vljepa.predictor.Predictor`.
        """
        root = weights_dir()
        if not root.is_dir():
            self.reason = "vljepa/weights/ missing (run download_weights.py)"
            return False
        checkpoint = root / "open-vljepa.pt"
        if not checkpoint.is_file():
            self.reason = "open-vljepa.pt missing (run download_weights.py)"
            return False
        visual_dir, text_dir = root / "vjepa2", root / "embeddinggemma"
        if not visual_dir.is_dir() or not text_dir.is_dir():
            self.reason = "vjepa2/ or embeddinggemma/ snapshot missing"
            return False
        try:
            from transformers import AutoModel, AutoTokenizer
            self.visual = AutoModel.from_pretrained(str(visual_dir), local_files_only=True)
            self.visual = self.visual.to(self.device).eval()
            self.text_tokenizer = AutoTokenizer.from_pretrained(str(text_dir), local_files_only=True)
            self.text = AutoModel.from_pretrained(str(text_dir), local_files_only=True).to(self.device).eval()
        except Exception as error:
            self.reason = f"tower load failed: {error}"
            return False
        checkpoint = root / "open-vljepa.pt"
        if checkpoint.is_file():
            try:
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                payload = state.get("model", state) if isinstance(state, dict) else state
                missing, unexpected = self.predictor.load_state_dict(payload, strict=False)
                if missing or unexpected:
                    self.reason = (f"open-vljepa.pt predictor mismatch "
                                   f"({len(missing)} missing, {len(unexpected)} unexpected); "
                                   "the open-vljepa predictor adapter is still required")
                    return False
            except Exception as error:
                self.reason = f"open-vljepa.pt load failed: {error}"
                return False
        self.mode = "vljepa"
        self.reason = None
        return True

    def encode_text(self, texts):
        if self.mode == "vljepa" and self.text is not None:
            inputs = self.text_tokenizer(texts, padding=True, truncation=True, max_length=256,
                                         return_tensors="pt").to(self.device)
            with torch.no_grad():
                hidden = self.text(**inputs).last_hidden_state
            mask = inputs["attention_mask"][..., None]
            return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return hash_embed(texts, self.width).to(self.device)

    def encode_frames(self, frames):
        """Encode a list of frame paths into one token per frame (or None)."""
        vectors = []
        for frame in frames or []:
            if isinstance(frame, str):
                with open(frame, "rb") as handle:
                    content = handle.read()
                vectors.append(_hash_vector(content.decode("latin-1"), self.width))
            else:
                vectors.append(_hash_vector(str(frame), self.width))
        if not vectors:
            return None, 0
        return torch.stack(vectors), len(vectors)
