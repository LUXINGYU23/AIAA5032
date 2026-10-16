"""Prepare pinned real WikiText paragraphs for the local byte-level training task.

Follows the reference trainer's cached Parquet/text-column preparation pattern.
Uses upstream train/validation/test partitions, never generated or repeated text.
Only a bounded training subset is extracted; validation/test remain separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import unicodedata
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(lock, item, cache):
    target = cache / Path(item["path"]).name
    expected = item["lfs"]["oid"]
    if target.exists() and sha(target) == expected:
        return target
    url = f"https://huggingface.co/datasets/{lock['dataset']}/resolve/{lock['revision']}/{item['path']}"
    part = target.with_suffix(".part")
    for attempt in range(3):
        try:
            print(f"Downloading {item['path']} ({item['size']:,} bytes)", flush=True)
            with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as f:
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
            if part.stat().st_size != item["size"] or sha(part) != expected:
                raise ValueError("upstream shard checksum mismatch")
            part.replace(target)
            return target
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("download did not complete")


def source_rows(path):
    row = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
        for text in batch.column(0).to_pylist():
            yield row, text
            row += 1


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def prepare(lock_path, output, cache, train_bytes):
    lock = json.loads(lock_path.read_text())
    cache = cache / lock["revision"]
    cache.mkdir(parents=True, exist_ok=True)
    request = {"lock": lock, "train_bytes": train_bytes, "script_sha256": sha(Path(__file__))}
    marker = output / ".preparing.json"
    if output.exists():
        completed = output / "manifest.json"
        if completed.is_file():
            existing = json.loads(completed.read_text())
            if (existing["source"] == lock and existing["protocol"]["train_target_bytes"] == train_bytes
                    and existing["preparation_script_sha256"] == request["script_sha256"]
                    and all(sha(output / f"{s}.txt") == d["sha256"] for s,d in existing["splits"].items())):
                print(f"Existing verified dataset: {completed}", flush=True)
                return
            raise ValueError("existing dataset differs from requested preparation")
        if not marker.is_file() or json.loads(marker.read_text()) != request:
            raise ValueError("output exists without a matching preparation marker; use a new directory")
    output.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(request, indent=2)+"\n")
    manifest = {"schema": "research_loop.text-dataset.v1", "source": lock,
        "synthetic": False, "preparation_script_sha256": sha(Path(__file__)),
        "protocol": {"train_target_bytes": train_bytes, "train_selection": "first source rows from first training shard until target reached",
            "splits": "upstream train / validation / test mapped to train / validation / holdout",
            "text_transform": "concatenate original nonempty text rows, skipping duplicate long paragraphs; no generation, repetition or paraphrasing",
            "tokenizer": "UTF-8 bytes, 256 fixed symbols; no tokenizer fit on evaluation data",
            "duplicate_check": "NFKC + whitespace-normalized paragraphs of at least 200 characters are globally deduplicated; short shared headings retained; not near-duplicate detection"},
        "splits": {}}
    seen_hashes = set()
    for split, prefix in (("train", "train-"), ("validation", "validation-"), ("holdout", "test-")):
        item = next(i for i in lock["shards"] if Path(i["path"]).name.startswith(prefix))
        source = download(lock, item, cache)
        destination = output / f"{split}.txt"
        records, hashes, written, skipped = [], set(), 0, 0
        with destination.open("wb") as f:
            for row, text in source_rows(source):
                norm = normalized(text)
                if not norm:
                    continue
                text_hash = hashlib.sha256(norm.encode()).hexdigest()
                informative = len(norm) >= 200
                if informative and (text_hash in seen_hashes or text_hash in hashes):
                    skipped += 1
                    continue
                encoded = text.encode("utf-8")
                records.append({"source_row": row, "byte_offset": written,
                                "bytes": len(encoded), "normalized_sha256": text_hash,
                                "deduplicated_paragraph": informative})
                f.write(encoded)
                written += len(encoded)
                if informative:
                    hashes.add(text_hash)
                if split == "train" and written >= train_bytes:
                    break
        if not records or (split == "train" and written < train_bytes):
            raise ValueError("insufficient real source text")
        seen_hashes.update(hashes)
        manifest["splits"][split] = {"path": str(destination), "upstream_shard": item["path"],
            "bytes": written, "sha256": sha(destination), "record_count": len(records),
            "duplicate_long_paragraphs_removed": skipped, "records": records}
        print(f"{split}: {len(records)} source rows, {written:,} bytes, {skipped} duplicate long paragraphs removed", flush=True)
    manifest["cross_split_long_paragraph_overlap"] = 0
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    marker.unlink()
    print(f"Verified dataset manifest: {output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("configs/data/wikitext103.lock.json"))
    parser.add_argument("--output", type=Path, default=Path("data/wikitext103"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/datasets/wikitext103"))
    parser.add_argument("--train-bytes", type=int, default=8 * 1024 * 1024)
    args = parser.parse_args()
    if args.train_bytes < 1:
        parser.error("--train-bytes must be positive")
    prepare(args.lock, args.output, args.cache, args.train_bytes)
