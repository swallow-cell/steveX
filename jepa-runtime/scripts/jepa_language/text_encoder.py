"""Frozen text features shared by training and the JSONL inference process."""

import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import torch
from torch.nn.functional import pad

MODEL_ID = "google/embeddinggemma-300m"
MAX_TOKENS = 256


class TextEncoder:
    def __init__(self, cache, mode="tokens", revision=None, model_path=None, device="cpu"):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.device = device
        self.model = None
        self.memory = {}
        self.misses = 0
        self.encode_ms = 0.0
        if mode == "smoke":
            self.width = 64
            self.identity = {"mode": mode, "version": 1, "max_tokens": MAX_TOKENS}
            return
        if not revision or (not model_path and (len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision))):
            raise ValueError("EmbeddingGemma requires a pinned Hugging Face commit or a versioned local snapshot")
        import transformers
        from transformers import AutoConfig, AutoTokenizer

        source = model_path or MODEL_ID
        options = {"local_files_only": bool(model_path)}
        if not model_path:
            options["revision"] = revision
        self.source = source
        self.options = options
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        if mode == "sentences":
            self._load_model()
            self.width = self.model.get_sentence_embedding_dimension()
            dtype = next(self.model.parameters()).dtype
        else:
            config = AutoConfig.from_pretrained(source, **options)
            self.width = config.hidden_size
            self.dtype = config.dtype or torch.float32
            dtype = self.dtype
        tokenizer_version = hashlib.sha256(self.tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
        self.identity = {"mode": mode, "model": MODEL_ID, "revision": revision, "tokenizer": tokenizer_version,
                         "transformers": transformers.__version__, "max_tokens": MAX_TOKENS,
                         "dtype": str(dtype), "device_type": str(device).split(":")[0]}
        if mode == "sentences":
            from importlib.metadata import version

            self.identity["sentence_transformers"] = version("sentence-transformers")

    def _load_model(self):
        if self.model is not None:
            return
        if self.mode == "sentences":
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.source, device=self.device, **self.options).eval().requires_grad_(False)
        else:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(self.source, dtype=self.dtype,
                                                   **self.options).to(self.device).eval().requires_grad_(False)

    def release_model(self):
        if self.model is not None:
            self.model = None
            gc.collect()

    def _key(self, text):
        return hashlib.sha256(json.dumps([self.identity, text], ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def _encode(self, texts):
        if self.mode == "smoke":
            out = []
            for text in texts:
                if len(text) + 1 > MAX_TOKENS:
                    raise ValueError(f"Smoke text exceeds {MAX_TOKENS} character tokens")
                ids = [0, *(1 + ord(char) % (self.width - 1) for char in text)]
                out.append(torch.nn.functional.one_hot(torch.tensor(ids), self.width).float())
            return out
        inputs = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if inputs["input_ids"].shape[1] > MAX_TOKENS:
            raise ValueError(f"Text exceeds {MAX_TOKENS} tokens")
        self._load_model()
        if self.mode == "sentences":
            with torch.no_grad():
                return [row[None].float().cpu() for row in self.model.encode(texts, convert_to_tensor=True)]
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            values = self.model(**inputs).last_hidden_state
        return [row[valid.bool()].float().cpu() for row, valid in zip(values, inputs["attention_mask"])]

    def precompute(self, texts, batch_size=32):
        pending = {}
        for text in dict.fromkeys(texts):
            if text in self.memory:
                continue
            target = self.cache / f"{self._key(text)}.pt"
            if target.exists():
                self.memory[text] = torch.load(target, map_location="cpu", weights_only=True)
            else:
                pending[text] = target
        texts = list(pending)
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            started = time.perf_counter()
            values = self._encode(batch)
            self.encode_ms += (time.perf_counter() - started) * 1000
            self.misses += len(batch)
            for text, value in zip(batch, values):
                with tempfile.NamedTemporaryFile(dir=self.cache, suffix=".pt", delete=False) as temp:
                    filename = temp.name
                try:
                    torch.save(value, filename)
                    os.replace(filename, pending[text])
                finally:
                    Path(filename).unlink(missing_ok=True)
                self.memory[text] = value

    def padded(self, texts, device):
        self.precompute(texts)
        rows = [self.memory[text] for text in texts]
        length = max(len(row) for row in rows)
        batch = torch.stack([pad(row, (0, 0, 0, length - len(row))) for row in rows])
        valid = torch.arange(length)[None] < torch.tensor([len(row) for row in rows])[:, None]
        return batch.to(device), valid.to(device)

    def means(self, texts, device):
        self.precompute(texts)
        return torch.stack([self.memory[text].mean(0) for text in texts]).to(device)


def check_consistency(encoder):
    texts = ["只做一把木镐", "保留四块木板，然后再做两把木镐"]
    batch = encoder._encode(texts)
    for text, actual in zip(texts, batch):
        torch.testing.assert_close(actual, encoder._encode([text])[0], atol=2e-4, rtol=2e-4)
    padded, mask = encoder.padded(texts, "cpu")
    for index, actual in enumerate(batch):
        torch.testing.assert_close(padded[index][mask[index]], actual, atol=2e-4, rtol=2e-4)
    encoder.memory.clear()
    cached, cached_mask = encoder.padded(texts, "cpu")
    torch.testing.assert_close(cached, padded, atol=0, rtol=0)
    torch.testing.assert_close(cached_mask, mask)
    try:
        encoder._encode(["木镐 " * MAX_TOKENS])
    except ValueError:
        return
    raise AssertionError("Oversized input was accepted")
