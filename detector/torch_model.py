"""One text-only PyTorch implementation shared by training, validation and the CLI."""

import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models/gpu"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def segments(size, width, limit=3):
    """Non-overlapping, equally spread slices. Avoid a tiny final window."""
    n = min(limit, max(1, (size + width - 1) // width))
    if n * width >= size:
        return [slice(i * size // n, (i + 1) * size // n) for i in range(n)]
    if n == 1:
        return [slice(0, width)]
    pos = [i * (size - width) // (n - 1) for i in range(n)]
    return [slice(p, p + width) for p in pos]


class TokenWindows:
    def __init__(self, path, tokens, windows, prefix):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.windows = windows
        self.prefix = self.tok.encode(prefix, add_special_tokens=False) if prefix else []
        # These pinned fast tokenizers have a one-token BOS and one-token EOS.
        self.start, self.end = self.tok.encode("", add_special_tokens=True)
        self.width = tokens - 2 - len(self.prefix)
        if self.width < 1 or windows not in (1, 2, 3):
            raise ValueError("Invalid token/window budget")
        self.pad = self.tok.pad_token_id

    def __call__(self, texts):
        if not texts:
            return []
        pieces = []
        counts = []
        for text in texts:
            parts = segments(len(text), 2400, self.windows) if len(text) > 7200 else [slice(None)]
            counts.append(len(parts))
            for part in parts:
                s = unicodedata.normalize("NFC", text[part])
                pieces.append(re.sub(r"\s+", " ", s).strip())
        stream = iter(self.tok(pieces, add_special_tokens=False, verbose=False)["input_ids"])
        result = []
        for n in counts:
            chunks = []
            for k in range(n):
                ids = next(stream)
                if n == 1:
                    chunks.extend(ids[s] for s in segments(len(ids), self.width, self.windows))
                else:
                    start = k * max(0, len(ids) - self.width) // (n - 1)
                    chunks.append(ids[start : start + self.width])
            result.append([[self.start] + self.prefix + c + [self.end] for c in chunks])
        return result


def padded(docs, pad, device):
    windows = [w for doc in docs for w in doc]
    width = (max(map(len, windows)) + 7) // 8 * 8
    tokens = np.full((len(windows), width), pad, dtype=np.int64)
    mask = np.zeros_like(tokens)
    for i, w in enumerate(windows):
        tokens[i, : len(w)] = w
        mask[i, : len(w)] = 1
    # A tiny fixed-width reduction avoids atomic scatter-add on CUDA.
    sizes = [len(d) for d in docs]
    indices = np.cumsum([0] + sizes[:-1])[:, None] + np.arange(max(sizes))
    valid = np.arange(max(sizes))[None, :] < np.array(sizes)[:, None]
    return tuple(
        torch.as_tensor(a, device=device) for a in (tokens, mask, np.where(valid, indices, 0), valid)
    )


class LoRA(nn.Module):
    """Rank 8, alpha 16, fused mmBERT QKV and attention output only."""

    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.a = nn.Linear(layer.in_features, 8, bias=False)
        self.b = nn.Linear(8, layer.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.b(self.a(F.dropout(x, 0.05, self.training)))


class Encoder(nn.Module):
    def __init__(self, recipe, *, restoring=False):
        super().__init__()
        self.recipe = recipe
        base = ROOT / "models/base" / recipe["base"]
        self.tokenize = TokenWindows(base, recipe["tokens"], recipe["windows"], recipe["prefix"])
        if restoring and recipe["mode"] == "full":
            # The full checkpoint already contains all encoder parameters.
            config = AutoConfig.from_pretrained(base, local_files_only=True)
            self.body = AutoModel.from_config(config, attn_implementation="sdpa", dtype=torch.float32)
        else:
            self.body, info = AutoModel.from_pretrained(
                base,
                local_files_only=True,
                weights_only=True,
                use_kernels=False,
                attn_implementation="sdpa",
                output_loading_info=True,
                dtype=torch.float32,
            )
            if info["missing_keys"] or info["mismatched_keys"]:
                raise ValueError(f"Incomplete encoder: {info}")
        self.body.requires_grad_(False)
        modern = hasattr(self.body, "layers")
        blocks = self.body.layers if modern else self.body.encoder.layer
        mode = recipe["mode"]
        if mode == "partial":
            blocks[-4:].requires_grad_(True)
            if modern:
                self.body.final_norm.requires_grad_(True)
        elif mode == "full":
            self.body.requires_grad_(True)
            if getattr(self.body, "pooler", None) is not None:
                self.body.pooler.requires_grad_(False)
        elif mode == "lora":
            if not modern:
                raise ValueError("LoRA targets only validated for mmBERT")
            for layer in blocks:
                layer.attn.Wqkv = LoRA(layer.attn.Wqkv)
                layer.attn.Wo = LoRA(layer.attn.Wo)
        elif mode != "frozen":
            raise ValueError(mode)
        self.head = nn.Linear(self.body.config.hidden_size, 1)

    def embeddings(self, docs):
        x, mask, idx, valid = padded(docs, self.tokenize.pad, self.head.weight.device)
        h = self.body(input_ids=x, attention_mask=mask).last_hidden_state.float()
        mean = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        cls = h[:, 0]

        def pool(z):
            z = (z[idx] * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
            return F.normalize(z, dim=-1) if self.recipe["mode"] == "frozen" else z

        return pool(mean), pool(cls)

    def forward(self, docs):
        features = self.embeddings(docs)[int(self.recipe["pool"] == "cls")]
        return self.head(features).flatten().float()

    def learned(self):
        return {
            k: p.detach().cpu().contiguous().clone()
            for k, p in self.named_parameters()
            if p.requires_grad
        }

    def restore(self, path):
        weights = load_file(path)
        keys = {k for k, p in self.named_parameters() if p.requires_grad}
        if set(weights) != keys:
            raise ValueError("Checkpoint parameters do not match recipe")
        self.load_state_dict(weights, strict=False)


@torch.inference_mode()
def infer(model, docs, batch=16, features=False):
    model.eval()
    if not docs:
        return np.array([])
    order = sorted(range(len(docs)), key=lambda i: (len(docs[i]), max(map(len, docs[i]))))
    results = []
    for i in range(0, len(order), batch):
        chunk = [docs[j] for j in order[i : i + batch]]
        z = torch.stack(model.embeddings(chunk), 1) if features else model(chunk)
        results.append(z.cpu().numpy())
    return np.concatenate(results)[np.argsort(order)].astype(float)


class TorchDetector:
    def __init__(self, device="cuda", config=OUT / "selected.json"):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch.")
        self.device = device
        start = time.monotonic()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.cfg = json.loads(Path(config).read_text())
        self.name = self.cfg["name"]
        self.threshold = self.cfg["threshold"]
        for file, expected in self.cfg["files"].items():
            if not (ROOT / file).is_file():
                raise FileNotFoundError(
                    f"Missing model file: {file}. Extract models/ from web_detector.zip "
                    "into the project root (see README.md)."
                )
            if digest(ROOT / file) != expected:
                raise ValueError("Checksum mismatch: " + file)
        self.model = Encoder(self.cfg["recipe"], restoring=True)
        self.model.restore(OUT / (self.name + ".safetensors"))
        self.model.to(device).eval()
        sync(device)
        self.load_s = time.monotonic() - start
        self.tokens = self.windows = self.token_s = self.forward_s = 0

    def predict(self, texts):
        start = time.monotonic()
        docs = self.model.tokenize(texts)
        self.token_s += time.monotonic() - start
        self.tokens += sum(len(w) for doc in docs for w in doc)
        self.windows += sum(map(len, docs))
        start = time.monotonic()
        y = infer(self.model, docs)
        self.forward_s += time.monotonic() - start
        # No linguistic evidence in an empty document. A neutral logit is
        # below the frozen operating threshold. The encoder sees BOS/EOS only.
        for i, text in enumerate(texts):
            if not text.strip():
                y[i] = 0.0
        return y

    def profile(self):
        return dict(
            model=self.name,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name() if self.device == "cuda" else "cpu",
            vram_mib=torch.cuda.max_memory_allocated() / 2**20 if self.device == "cuda" else 0,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if self.device == "cuda" else 0,
            load_s=self.load_s,
            tokenization_s=self.token_s,
            forward_s=self.forward_s,
            tokens=self.tokens,
            windows=self.windows,
            tokens_s=self.tokens / max(1e-9, self.forward_s),
        )
