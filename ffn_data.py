"""Prepare the shared KorQuAD character corpus and read paragraph-local LM windows."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata
from urllib.request import urlopen
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import Dataset


PAD, UNK, BOS, EOS = range(4)
CONTEXT = 128
FORMAT_VERSION = 1
SOURCE_PAGE = "https://korquad.github.io/category/1.0_KOR.html"
SOURCE_URL = "https://korquad.github.io/dataset/KorQuAD_v1.0_{}.json"


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


@contextmanager
def _scratch_directory(parent: Path):
    directory = parent / f".ffn-prepare-{uuid4().hex}"
    # Windows 3.13 gives mkdir(0700) a special ACL that can exclude a managed
    # workspace identity. Inherit the permissions of the chosen parent there.
    directory.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def _input_file(output_dir: Path, role: str, supplied) -> tuple[Path, dict]:
    url = SOURCE_URL.format(role)
    path = Path(supplied) if supplied is not None else output_dir / "raw" / url.rsplit("/", 1)[-1]
    if supplied is None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as download:
            temp = Path(download.name)
        try:
            with urlopen(url, timeout=60) as response, temp.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            # Avoid caching an error page or a truncated response as a successful download.
            with temp.open(encoding="utf-8-sig") as stream:
                if not isinstance(json.load(stream)["data"], list):
                    raise ValueError(f"Invalid KorQuAD data in {url}")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return path, {
        "source": url if supplied is None else str(path.resolve()),
        "official_url": url,
        "filename": path.name,
        "sha256": _sha256(path),
    }


@dataclass
class Paragraph:
    title: str
    context: str
    article_index: int
    paragraph_index: int


def _read_source(path: Path) -> tuple[set[str], list[Paragraph], dict]:
    with path.open(encoding="utf-8-sig") as stream:
        articles = json.load(stream)["data"]
    titles = set()
    records = []
    counts = Counter(dict.fromkeys((
        "articles", "paragraphs", "empty_title_articles",
        "empty_title_paragraphs", "empty_context_paragraphs",
    ), 0))
    for a, article in enumerate(articles):
        paragraphs = article["paragraphs"]
        title = normalize(article["title"])
        counts["articles"] += 1
        counts["paragraphs"] += len(paragraphs)
        if not title:
            counts["empty_title_articles"] += 1
            counts["empty_title_paragraphs"] += len(paragraphs)
            continue
        titles.add(title)
        for p, paragraph in enumerate(paragraphs):
            context = normalize(paragraph["context"])
            if context:
                records.append(Paragraph(title, context, a, p))
            else:
                counts["empty_context_paragraphs"] += 1
    return titles, records, dict(counts)


def _split_sources(train_path: Path, dev_path: Path):
    _, train_rows, train_counts = _read_source(train_path)
    dev_titles, dev_rows, dev_counts = _read_source(dev_path)
    train_titles = {r.title for r in train_rows}
    eligible = sorted(train_titles - dev_titles, key=lambda t: (hashlib.sha256(t.encode()).digest(), t))
    val_size = len(eligible) // 10
    val_titles = set(eligible[:val_size])
    assignments = {"train": eligible[val_size:], "val": eligible[:val_size], "test": sorted(dev_titles)}
    buckets = {"train": [], "val": [], "test": dev_rows}
    overlap_rows = 0
    for row in train_rows:
        if row.title in dev_titles:
            overlap_rows += 1
        else:
            buckets["val" if row.title in val_titles else "train"].append(row)
    exclusions = {
        "source_counts": {"train": train_counts, "dev": dev_counts},
        "train_titles_in_dev": len(train_titles & dev_titles),
        "train_paragraphs_with_dev_title": overlap_rows,
        "duplicate_paragraphs": {},
    }
    # Recording the owning split also distinguishes within-split from cross-split removals.
    owners = {}
    retained = {}
    for split in ("test", "val", "train"):
        retained[split] = []
        duplicates = Counter()
        for row in buckets[split]:
            owner = owners.get(row.context)
            if owner is not None:
                duplicates[owner] += 1
                continue
            owners[row.context] = split
            retained[split].append(row)
        exclusions["duplicate_paragraphs"][split] = dict(duplicates)
    return retained, assignments, exclusions


def _span(start: int, end: int) -> slice:
    """Take at most CONTEXT + 1 IDs, staying inside the paragraph."""
    return slice(start, min(start + CONTEXT + 1, end))


def _save_split(directory: Path, split: str, records: list[Paragraph], char_ids: dict) -> dict:
    expected_targets = sum(len(row.context) + 1 for row in records)
    tokens = np.empty(expected_targets + len(records), dtype=np.int32)
    # At each paragraph boundary store cumulative ID count and cumulative window count.
    offsets = np.zeros((len(records) + 1, 2), dtype=np.int64)
    cursor = windows = counted_targets = 0
    with (directory / f"{split}.jsonl").open("w", encoding="utf-8") as manifest:
        for i, row in enumerate(records):
            ids = [BOS, *(char_ids.get(c, UNK) for c in row.context), EOS]
            end = cursor + len(ids)
            tokens[cursor:end] = ids
            for start in range(cursor, end - 1, CONTEXT):
                window = tokens[_span(start, end)]
                counted_targets += int(np.count_nonzero(window[1:] != PAD))
                windows += 1
            cursor = end
            offsets[i + 1] = cursor, windows
            record = {
                "title": row.title, "article_index": row.article_index,
                "paragraph_index": row.paragraph_index,
                "context_sha256": hashlib.sha256(row.context.encode()).hexdigest(),
            }
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    if counted_targets != expected_targets:
        raise RuntimeError(f"{split}: expected {expected_targets} targets but counted {counted_targets}")
    np.save(directory / f"{split}.ids.npy", tokens, allow_pickle=False)
    np.save(directory / f"{split}.offsets.npy", offsets, allow_pickle=False)
    return {
        "titles": len({row.title for row in records}), "paragraphs": len(records),
        "windows": windows, "targets": counted_targets, "expected_targets": expected_targets,
    }


def load_metadata(data_dir) -> dict:
    with (Path(data_dir) / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata["format_version"] != FORMAT_VERSION:
        raise ValueError("Incompatible prepared data format. Run data preparation again.")
    return metadata


def prepare_data(output_dir, train_path=None, dev_path=None) -> dict:
    """Prepare once from local files or the official downloads and return the metadata."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    train, train_info = _input_file(root, "train", train_path)
    dev, dev_info = _input_file(root, "dev", dev_path)
    signature = f"{FORMAT_VERSION}/{train_info['sha256']}/{dev_info['sha256']}"
    fingerprint = hashlib.sha256(signature.encode()).hexdigest()
    directory = root / fingerprint
    if (root / "metadata.json").exists():
        with (root / "metadata.json").open(encoding="utf-8") as stream:
            previous = json.load(stream)
        if previous.get("fingerprint") == fingerprint and directory.is_dir():
            return previous

    retained, assignments, exclusions = _split_sources(train, dev)
    chars = sorted({c for row in retained["train"] for c in row.context})
    char_ids = {c: i for i, c in enumerate(chars, 4)}
    with _scratch_directory(root) as scratch:
        staged = scratch / "artifacts"
        staged.mkdir()
        _write_json(staged / "vocab.json", {
            "special_ids": {"PAD": PAD, "UNK": UNK, "BOS": BOS, "EOS": EOS},
            "char_to_id": char_ids,
        })
        _write_json(staged / "title_splits.json", assignments)
        splits = {
            split: _save_split(staged, split, retained[split], char_ids)
            for split in ("train", "val", "test")
        }
        metadata = {
            "format_version": FORMAT_VERSION, "fingerprint": fingerprint,
            "artifacts_dir": directory.name, "source_page": SOURCE_PAGE,
            "sources": {"train": train_info, "dev": dev_info},
            "exclusions": exclusions, "splits": splits, "vocab_size": len(chars) + 4,
            "context": CONTEXT,
        }
        # Publish the complete immutable artifact set before switching the metadata pointer.
        try:
            staged.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
        staged_meta = scratch / "metadata.json"
        _write_json(staged_meta, metadata)
        os.replace(staged_meta, root / "metadata.json")
    return metadata


class WindowDataset(Dataset):
    """Read non-overlapping target windows from memory-mapped paragraph token IDs."""

    def __init__(self, data_dir, split: str, *, metadata=None):
        meta = load_metadata(data_dir) if metadata is None else metadata
        if split not in meta["splits"]:
            raise ValueError(f"Unknown split {split!r}")
        directory = Path(data_dir) / meta["artifacts_dir"]
        self.tokens = np.load(directory / f"{split}.ids.npy", mmap_mode="r", allow_pickle=False)
        self.offsets = np.load(directory / f"{split}.offsets.npy", mmap_mode="r", allow_pickle=False)
        self.window_ends = self.offsets[1:, 1]
        self.window_count = int(self.offsets[-1, 1])

    def __len__(self) -> int:
        return self.window_count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        p = int(self.window_ends.searchsorted(index, side="right"))
        token_start, window_start = self.offsets[p]
        start = int(token_start) + (index - int(window_start)) * CONTEXT
        ids = self.tokens[_span(start, int(self.offsets[p + 1, 0]))]
        length = len(ids) - 1
        pair = np.full((2, CONTEXT), PAD, dtype=np.int64)
        pair[0, :length] = ids[:-1]
        pair[1, :length] = ids[1:]
        x, y = torch.from_numpy(pair).unbind(0)
        return x, y
