"""Small real GPT worker; training and scoring use separately loaded checkpoints.

The fixed causal attention / residual MLP structure and cosine schedule are
reduced from the training implementation described in THIRD_PARTY_NOTICES.md.
Byte tokenization makes cross entropy / log(2) exactly bits per byte.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.projection = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = [a.view(b, t, self.heads, c // self.heads).transpose(1, 2) for a in (q, k, v)]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.projection(out.transpose(1, 2).contiguous().view(b, t, c))
        return x + self.mlp(self.norm2(x))


class ByteGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config.get("width", 64), config.get("heads", 4)
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.embedding = nn.Embedding(256, width)
        self.position = nn.Embedding(config.get("block_size", 32), width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(config.get("layers", 2))))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, 256, bias=False)

    def forward(self, x):
        x = self.embedding(x) + self.position(torch.arange(x.shape[1], device=x.device))
        return self.head(self.norm(self.blocks(x)))


def score_checkpoint(path, config, split, device):
    model = ByteGPT(config).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    data = torch.tensor(list(Path(config[f"{split}_path"]).read_bytes()), dtype=torch.long)
    block = config.get("block_size", 32)
    loss, count = 0., 0
    with torch.inference_mode():
        for start in range(0, min(len(data) - 1, config.get("eval_bytes", 4096)), block):
            x, y = data[start:start+block], data[start+1:start+block+1]
            if len(x) != len(y):
                x = x[:len(y)]
            logits = model(x[None].to(device))
            loss += F.cross_entropy(logits.reshape(-1, 256), y.to(device), reduction="sum").item()
            count += len(y)
    return loss / count / math.log(2), count


def main():
    request = Path(sys.argv[1])
    spec = json.loads(request.read_text())
    config, params = spec["config"], spec["parameters"]
    torch.set_num_threads(config.get("threads", 2))
    torch.manual_seed(config.get("training_seed", 123))
    device = config.get("device", "cpu")
    checkpoint = request.parent / "checkpoint.pt"
    if spec["holdout"]:
        if not checkpoint.is_file():
            raise ValueError("holdout requires the selected trial's existing checkpoint")
        bpb, count = score_checkpoint(checkpoint, config, "holdout", device)
        metrics = {"bpb": bpb, "bytes_scored": count, "split": "holdout"}
    else:
        model = ByteGPT(config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
        data = torch.tensor(list(Path(config["train_path"]).read_bytes()), dtype=torch.long)
        block, batch = config.get("block_size", 32), config.get("batch_size", 8)
        steps, started = 0, time.monotonic()
        max_steps = config.get("max_steps", 100)
        for step in range(max_steps):
            elapsed = time.monotonic() - started
            if elapsed >= config.get("train_seconds", 10) and steps:
                break
            progress = max(step / max_steps, elapsed / config.get("train_seconds", 10))
            warm = params["warmup_fraction"]
            factor = ((progress + 1 / max_steps) / warm if warm and progress < warm else
                      params["final_lr_ratio"] + (1 - params["final_lr_ratio"]) * .5 *
                      (1 + math.cos(math.pi * min(1., max(0., (progress - warm) / (1 - warm))))))
            for group in optimizer.param_groups:
                group["lr"] = params["learning_rate"] * min(1., factor)
            starts = torch.randint(len(data) - block - 1, (batch,))
            x = torch.stack([data[i:i+block] for i in starts]).to(device)
            y = torch.stack([data[i+1:i+block+1] for i in starts]).to(device)
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            steps += 1
        train_seconds = time.monotonic() - started
        torch.save(model.cpu().state_dict(), checkpoint)
        del model, optimizer
        bpb, count = score_checkpoint(checkpoint, config, "validation", device)
        metrics = {"bpb": bpb, "bytes_scored": count, "split": "validation", "steps": steps,
                   "train_seconds": train_seconds, "device": device, "checkpoint": str(checkpoint)}
    if not math.isfinite(bpb):
        raise ValueError("nonfinite checkpoint BPB")
    (request.parent / ("holdout-metrics.json" if spec["holdout"] else "metrics.json")).write_text(
        json.dumps(metrics, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
