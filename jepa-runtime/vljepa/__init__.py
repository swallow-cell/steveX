"""VL-JEPA System1 skeleton for SteveX.

Only the interface is fixed here; real weights (V-JEPA2 ViT-L, Llama-3.2-1B
predictor, EmbeddingGemma-300m) are loaded by ``VLJEPABackbone.load`` once they
are vendored under ``jepa-runtime/vljepa/weights/``.
"""
from .backbone import VLJEPABackbone
from .state_encoder import StateEncoder, tokenize
from .model import VLJEPASystem1, action_text

__all__ = ["VLJEPABackbone", "StateEncoder", "tokenize", "VLJEPASystem1", "action_text"]
