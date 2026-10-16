"""Score a trained candidate checkpoint with task-owned validation code."""

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from prepare import EVAL_TOKENS, MAX_SEQ_LEN, Tokenizer, get_token_bytes, make_dataloader


CHECKPOINT = Path("/result/checkpoint.pt")
BATCH_SIZE = 64


def main():
    with CHECKPOINT.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if (not isinstance(saved, dict)
            or not isinstance(saved.get("config"), dict)
            or not isinstance(saved.get("state_dict"), dict)):
        raise ValueError("candidate checkpoint is invalid")

    spec = importlib.util.spec_from_file_location("research_loop_candidate", "/work/real_train.py")
    if spec is None or spec.loader is None:
        raise ValueError("candidate model cannot be loaded")
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = candidate
    spec.loader.exec_module(candidate)
    config = candidate.GPTConfig(**saved["config"])
    with torch.device("meta"):
        model = candidate.GPT(config)
    model.to_empty(device="cuda")
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    model = torch.compile(model, dynamic=False)
    del saved["state_dict"]

    tokenizer = Tokenizer.from_directory()
    token_bytes = get_token_bytes(device="cuda")
    loader = make_dataloader(tokenizer, BATCH_SIZE, MAX_SEQ_LEN, "val")
    steps = EVAL_TOKENS // (BATCH_SIZE * MAX_SEQ_LEN)
    total_nats = 0.0
    total_bytes = 0
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(steps):
            x, y, _ = next(loader)
            logits = model(x)
            if (not isinstance(logits, torch.Tensor)
                    or logits.shape != (BATCH_SIZE, MAX_SEQ_LEN, tokenizer.get_vocab_size())):
                raise ValueError("candidate model did not return token logits")
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                   y.reshape(-1), reduction="none")
            byte_lengths = token_bytes[y.reshape(-1)]
            mask = byte_lengths > 0
            total_nats += (loss * mask).sum().item()
            total_bytes += byte_lengths.sum().item()
    bpb = total_nats / (math.log(2) * total_bytes)
    if not math.isfinite(bpb) or bpb <= 0:
        raise ValueError("trusted nanoGPT score is invalid")
    print(json.dumps({
        "schema": "research_loop.nanogpt-trusted-score.v1",
        "val_bpb": bpb,
        "checkpointSha256": digest,
        "evaluatedTokens": steps * BATCH_SIZE * MAX_SEQ_LEN,
        "evaluatedBytes": total_bytes,
        "training": {key: saved[key] for key in (
            "training_seconds", "total_tokens_M", "num_steps", "num_params_M", "depth")},
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
