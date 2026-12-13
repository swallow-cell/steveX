"""Synthetic test for the open-vljepa predictor adapter (no real weights needed)."""
import tempfile
from pathlib import Path

import torch
from transformers import LlamaConfig

from vljepa.adapter import load_predictor
from vljepa.predictor import Predictor


def main():
    config = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         vocab_size=128, max_position_embeddings=64, rope_theta=10000.0,
                         rms_norm_eps=1e-5, hidden_act="silu", tie_word_embeddings=True,
                         bos_token_id=1, eos_token_id=2)
    model = Predictor(llama_config=config, n_keep_layers=2, vis_dim=8, proj_dim=16)
    state = {f"predictor.{key}": value for key, value in model.state_dict().items()}
    state["x_encoder.projector.weight"] = torch.zeros(1)  # must be ignored
    state["y_encoder.projector.weight"] = torch.zeros(1)  # must be ignored
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "best.pt"
        torch.save({"model_state_dict": state, "config": {}, "epoch": 1, "loss": 0.0}, path)
        loaded, checkpoint = load_predictor(path, llama_config=config, n_keep_layers=2,
                                            vis_dim=8, proj_dim=16)
    assert checkpoint["epoch"] == 1
    visual = torch.randn(1, 3, 8)
    ids = torch.tensor([[5, 6, 7]])
    mask = torch.tensor([[1, 1, 1]])
    with torch.no_grad():
        out = loaded(visual, ids, mask)
    assert out.shape == (1, 16), out.shape
    print("ADAPTER PASS", tuple(out.shape))


if __name__ == "__main__":
    main()
