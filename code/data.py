"""Data pipeline for the Multi30k English-German translation task.

The dataset shipped with the assignment is a HuggingFace ``datasets`` arrow dump::

    data/multi30k/{train,validation,test}/data-00000-of-00001.arrow

We read it with pyarrow directly (no need for the ``datasets`` package) and keep
the original train / validation / test split untouched.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import pyarrow as pa
import torch
from torch.utils.data import Dataset

PAD, UNK, BOS, EOS = 0, 1, 2, 3
PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Lower-case and split on word characters (keeps German umlauts)."""
    return _TOKEN_RE.findall(text.lower())


def read_split(data_dir: str, split: str) -> Tuple[List[str], List[str]]:
    path = os.path.join(data_dir, "multi30k", split, "data-00000-of-00001.arrow")
    with pa.memory_map(path, "r") as source:
        table = pa.ipc.open_stream(source).read_all()
    cols = table.to_pydict()
    return cols["en"], cols["de"]


class Vocab:
    def __init__(self, token2id: Dict[str, int]):
        self.token2id = token2id
        self.id2token = {i: t for t, i in token2id.items()}

    def __len__(self) -> int:
        return len(self.token2id)

    def encode(self, tokens: Sequence[str], add_bos: bool = False, add_eos: bool = True) -> List[int]:
        ids = [self.token2id.get(t, UNK) for t in tokens]
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids: Sequence[int], strip_specials: bool = True) -> List[str]:
        out = []
        for i in ids:
            if strip_specials and i in (PAD, BOS, EOS):
                continue
            out.append(self.id2token.get(int(i), UNK_TOKEN))
        return out

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"token2id": self.token2id}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["token2id"])

    @classmethod
    def build(cls, token_lists: Sequence[Sequence[str]], min_freq: int = 2) -> "Vocab":
        counter = Counter(t for tokens in token_lists for t in tokens)
        token2id = {tok: i for i, tok in enumerate(SPECIALS)}
        for tok, freq in counter.most_common():
            if freq >= min_freq and tok not in token2id:
                token2id[tok] = len(token2id)
        return cls(token2id)


class TranslationDataset(Dataset):
    """Stores token ids; padding happens in ``collate_fn``."""

    def __init__(self, src_texts: Sequence[str], tgt_texts: Sequence[str], src_vocab: Vocab,
                 tgt_vocab: Vocab, max_len: int = 50):
        self.items: List[Tuple[List[int], List[int]]] = []
        for src, tgt in zip(src_texts, tgt_texts):
            src_ids = src_vocab.encode(tokenize(src), add_bos=False, add_eos=True)
            tgt_ids = tgt_vocab.encode(tokenize(tgt), add_bos=True, add_eos=True)
            if len(src_ids) > max_len or len(tgt_ids) > max_len + 1:
                continue
            self.items.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.items[idx]


def collate_fn(batch: Sequence[Tuple[List[int], List[int]]]):
    src_batch, tgt_batch = zip(*batch)
    src_lens = torch.tensor([len(s) for s in src_batch], dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for t in tgt_batch], dtype=torch.long)
    src = torch.full((len(batch), int(src_lens.max())), PAD, dtype=torch.long)
    tgt_in = torch.full((len(batch), int(tgt_lens.max()) - 1), PAD, dtype=torch.long)
    tgt_out = torch.full((len(batch), int(tgt_lens.max()) - 1), PAD, dtype=torch.long)
    for i, (s, t) in enumerate(zip(src_batch, tgt_batch)):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_in[i, : len(t) - 1] = torch.tensor(t[:-1], dtype=torch.long)
        tgt_out[i, : len(t) - 1] = torch.tensor(t[1:], dtype=torch.long)
    return src, src_lens, tgt_in, tgt_out


class BucketBatchSampler:
    """Length-bucketed batches (short sentences together) reduce padding on CPU."""

    def __init__(self, lengths: Sequence[int], batch_size: int, shuffle: bool = True,
                 seed: int = 0):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        self.pools: List[List[int]] = []
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        for start in range(0, len(order), batch_size):
            self.pools.append(order[start:start + batch_size])
        self.lengths = lengths

    def __iter__(self):
        pools = [list(p) for p in self.pools]
        if self.shuffle:
            self.rng.shuffle(pools)
        for pool in pools:
            if self.shuffle:
                self.rng.shuffle(pool)
            # longest first so that pack_padded_sequence gets sorted lengths
            yield sorted(pool, key=lambda i: -self.lengths[i])

    def __len__(self) -> int:
        return len(self.pools)


def build_data(data_dir: str, vocab_dir: str, min_freq: int = 2, batch_size: int = 128,
               max_len: int = 50, seed: int = 0, max_train: int | None = None):
    """Build (or reload) vocabularies and the three dataloaders."""
    os.makedirs(vocab_dir, exist_ok=True)
    src_vocab_path = os.path.join(vocab_dir, "vocab_en.json")
    tgt_vocab_path = os.path.join(vocab_dir, "vocab_de.json")

    train_en, train_de = read_split(data_dir, "train")
    val_en, val_de = read_split(data_dir, "validation")
    test_en, test_de = read_split(data_dir, "test")

    if os.path.exists(src_vocab_path) and os.path.exists(tgt_vocab_path):
        src_vocab, tgt_vocab = Vocab.load(src_vocab_path), Vocab.load(tgt_vocab_path)
    else:
        src_vocab = Vocab.build([tokenize(t) for t in train_en], min_freq)
        tgt_vocab = Vocab.build([tokenize(t) for t in train_de], min_freq)
        src_vocab.save(src_vocab_path)
        tgt_vocab.save(tgt_vocab_path)

    if max_train is not None:
        train_en, train_de = train_en[:max_train], train_de[:max_train]

    train_set = TranslationDataset(train_en, train_de, src_vocab, tgt_vocab, max_len)
    val_set = TranslationDataset(val_en, val_de, src_vocab, tgt_vocab, max_len)
    test_set = TranslationDataset(test_en, test_de, src_vocab, tgt_vocab, max_len)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_sampler=BucketBatchSampler([len(s) for s, _ in train_set.items],
                                         batch_size, shuffle=True, seed=seed),
        collate_fn=collate_fn,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_sampler=BucketBatchSampler([len(s) for s, _ in val_set.items],
                                         batch_size, shuffle=False, seed=seed),
        collate_fn=collate_fn,
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_sampler=BucketBatchSampler([len(s) for s, _ in test_set.items],
                                         batch_size, shuffle=False, seed=seed),
        collate_fn=collate_fn,
    )
    meta = {
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
        "train_size": len(train_set),
        "val_size": len(val_set),
        "test_size": len(test_set),
    }
    return (src_vocab, tgt_vocab), (train_loader, val_loader, test_loader), meta
