"""Small shared helpers: seeding, metrics, json io."""
from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Dict, List, Sequence

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rouge_l(hyp: Sequence[str], ref: Sequence[str], beta: float = 1.2) -> Dict[str, float]:
    """Sentence-level ROUGE-L (LCS based), following the common beta=1.2 setting."""
    n, m = len(hyp), len(ref)
    if n == 0 or m == 0:
        return {"p": 0.0, "r": 0.0, "f": 0.0}
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if hyp[i - 1] == ref[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[n][m]
    p, r = lcs / n, lcs / m
    f = (1 + beta ** 2) * p * r / (r + beta ** 2 * p) if (p + r) > 0 else 0.0
    return {"p": p, "r": r, "f": f}


def corpus_rouge_l(hyps: Sequence[str], refs: Sequence[str]) -> float:
    scores = [rouge_l(h.split(), r.split())["f"] for h, r in zip(hyps, refs)]
    return float(np.mean(scores) * 100)


def corpus_bleu(hyps: Sequence[str], refs: Sequence[str], max_n: int) -> float:
    from sacrebleu.metrics import BLEU
    metric = BLEU(max_ngram_order=max_n, lowercase=True, tokenize="13a",
                  smooth_method="exp", effective_order=(max_n > 1))
    return float(metric.corpus_score(list(hyps), [list(refs)]).score)


def corpus_bertscore(hyps: Sequence[str], refs: Sequence[str], model_path: str,
                     batch_size: int = 16) -> Dict[str, float]:
    """BERTScore with microsoft/deberta-large-mnli as the backbone (default params).

    ``bert_score`` looks the layer number up in a hard-coded name table; when the
    weights are used from a local folder we register that folder with exactly the
    same layer (18) that the package uses for ``microsoft/deberta-large-mnli``.
    """
    import os

    import bert_score
    from bert_score.utils import model2layers

    if model_path not in model2layers:
        model2layers[model_path] = model2layers["microsoft/deberta-large-mnli"]
    P, R, F = bert_score.score(
        list(hyps), list(refs), model_type=model_path, lang="en",
        batch_size=batch_size, verbose=False, device="cpu",
    )
    return {
        "precision": float(P.mean().item() * 100),
        "recall": float(R.mean().item() * 100),
        "f1": float(F.mean().item() * 100),
    }


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def reset(self) -> None:
        self.t0 = time.time()

    def str(self) -> str:
        s = int(time.time() - self.t0)
        return f"{s // 60:d}m{s % 60:02d}s"


def write_lines(path: str, lines: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line.rstrip("\n") + "\n")


def read_lines(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def detokenize(tokens: Sequence[str]) -> str:
    """Join tokens and restore a minimum of punctuation spacing."""
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()
