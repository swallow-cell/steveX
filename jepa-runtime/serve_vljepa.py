"""VL-JEPA HTTP scorer.

    GET  /health  -> {"ok": true, "mode": "vljepa"}
    POST /score   {"image": <base64 | data-uri | path>, "instruction": "...",
                   "candidates": [{"id": "...", "text": "..."}], "state": {...}}
                  -> {"predictions": [{"id": "...", "score": ..., "latent": []}],
                      "embedding": [1536 floats]}

The image is one still frame; it is repeated into a 16-frame clip for V-JEPA2.
Inference is serialized with a lock (the towers are not thread-safe).
"""
from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from vljepa.adapter import load_predictor, load_y_encoder
from vljepa.vision import preprocess_frame

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "vljepa" / "weights"

LOCK = threading.Lock()
STATE = {}


def load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    STATE["device"] = device
    STATE["visual"] = AutoModel.from_pretrained(str(WEIGHTS / "vjepa2"), trust_remote_code=True).to(device).eval()
    STATE["predictor"], _ = load_predictor(WEIGHTS / "open-vljepa.pt", device=device)
    STATE["y_encoder"], _ = load_y_encoder(WEIGHTS / "open-vljepa.pt", WEIGHTS / "embeddinggemma", device=device)
    STATE["llama_tokenizer"] = AutoTokenizer.from_pretrained(str(WEIGHTS / "tokenizer_llama"))
    STATE["gemma_tokenizer"] = AutoTokenizer.from_pretrained(str(WEIGHTS / "embeddinggemma"))
    STATE["mode"] = "vljepa"


def score(image, instruction, candidates):
    device = STATE["device"]
    texts = [entry["text"] for entry in candidates]
    with torch.inference_mode():
        if image:
            pixels = preprocess_frame(image, frames=16).to(device)
            visual = STATE["visual"](pixels, skip_predictor=True).last_hidden_state
            query = STATE["llama_tokenizer"](instruction or "what should the agent do next?",
                                             return_tensors="pt").to(device)
            predicted = STATE["predictor"](visual, query["input_ids"], query["attention_mask"])
            mode = "vision"
        else:
            query = STATE["gemma_tokenizer"]([instruction or "what should the agent do next?"],
                                             return_tensors="pt", padding=True, truncation=True).to(device)
            predicted = STATE["y_encoder"](query["input_ids"], query["attention_mask"])
            mode = "text"
        encoded = STATE["gemma_tokenizer"](texts, return_tensors="pt", padding=True, truncation=True).to(device)
        target = STATE["y_encoder"](encoded["input_ids"], encoded["attention_mask"])
        similarity = torch.nn.functional.cosine_similarity(predicted.expand_as(target), target, dim=-1)
    scores = similarity.detach().float().cpu().tolist()
    return ([{"id": entry["id"], "score": value, "latent": []}
             for entry, value in zip(candidates, scores)],
            predicted.detach().float().cpu().squeeze(0).tolist(), mode)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _reply(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, {"ok": True, "mode": STATE.get("mode", "loading")})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/score":
            return self._reply(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            request = json.loads(self.rfile.read(length) or b"{}")
            image = request.get("image")
            candidates = request.get("candidates") or []
            if not candidates:
                raise ValueError("candidates required")
            with LOCK:
                predictions, embedding, mode = score(image, request.get("instruction", ""), candidates)
            self._reply(200, {"predictions": predictions, "embedding": embedding, "mode": mode})
        except Exception as error:  # noqa: BLE001
            self._reply(400, {"error": str(error)})


def main():
    load()
    port = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 8000
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"vljepa scorer on :{port} device={STATE['device']}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
