"""Evaluate a trained checkpoint on the Multi30k test split.

Metrics: BLEU-1/2/4, ROUGE-L, BERTScore (microsoft/deberta-large-mnli backbone).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import build_data
from models import (build_model_from_config, beam_search_rnn, beam_search_transformer,
                    greedy_decode_rnn, greedy_decode_transformer)
from utils import (corpus_bertscore, corpus_bleu, corpus_rouge_l, detokenize,
                   save_json)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def build_from_config(config):
    return build_model_from_config(config)


@torch.no_grad()
def translate(model, name, src, src_len, beam):
    if beam <= 1:
        if name in ("rnn", "rnn_attn"):
            return greedy_decode_rnn(model, src, src_len)
        return greedy_decode_transformer(model, src, src_len)
    if name in ("rnn", "rnn_attn"):
        return beam_search_rnn(model, src, src_len, beam=beam)
    return beam_search_transformer(model, src, src_len, beam=beam)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="rnn")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bertscore", action="store_true", default=True)
    p.add_argument("--no-bertscore", dest="bertscore", action="store_false")
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--out-dir", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--deberta", default=os.path.join(ROOT, ".hf_models", "deberta-large-mnli"))
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    ckpt_path = args.ckpt or os.path.join(args.out_dir, args.name, "best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    config = ckpt["config"]
    model = build_from_config(config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded {ckpt_path} (epoch {ckpt['epoch']}, val BLEU {ckpt['val_bleu']:.2f})", flush=True)

    (src_vocab, tgt_vocab), (_, _, test_loader), meta = build_data(
        args.data_dir, os.path.join(args.out_dir, "vocab"), batch_size=args.batch_size,
        max_len=config["max_len"])

    hyps_tok, refs_tok, srcs_tok = [], [], []
    t0 = time.time()
    n_done = 0
    for src, src_len, tgt_in, tgt_out in test_loader:
        ids = translate(model, config["model"], src, src_len, args.beam)
        rows = ids.tolist() if hasattr(ids, "tolist") else ids
        for row in rows:
            hyps_tok.append(tgt_vocab.decode(row))
        for row in tgt_out:
            refs_tok.append(tgt_vocab.decode(row.tolist()))
        for row in src:
            srcs_tok.append(src_vocab.decode(row.tolist()))
        n_done += src.size(0)
        if args.limit and n_done >= args.limit:
            break
    gen_time = time.time() - t0

    if args.limit:
        hyps_tok, refs_tok, srcs_tok = (hyps_tok[: args.limit], refs_tok[: args.limit],
                                        srcs_tok[: args.limit])

    refs_joined = [" ".join(tokens) for tokens in refs_tok]
    hyps_joined = [" ".join(tokens) for tokens in hyps_tok]
    hyps_text = [detokenize(tokens) for tokens in hyps_tok]
    refs_text = [detokenize(tokens) for tokens in refs_tok]
    srcs_text = [detokenize(tokens) for tokens in srcs_tok]

    metrics = {
        "name": args.name,
        "checkpoint": ckpt_path,
        "epoch": ckpt["epoch"],
        "val_bleu": ckpt["val_bleu"],
        "beam": args.beam,
        "n_test": len(hyps_tok),
        "gen_time_sec": gen_time,
        "bleu1": corpus_bleu(hyps_joined, refs_joined, 1),
        "bleu2": corpus_bleu(hyps_joined, refs_joined, 2),
        "bleu4": corpus_bleu(hyps_joined, refs_joined, 4),
        "rouge_l": corpus_rouge_l(hyps_joined, refs_joined),
    }
    metrics["bertscore"] = (corpus_bertscore(hyps_text, refs_text, args.deberta,
                                             batch_size=32)
                            if args.bertscore else None)
    metrics["avg_hyp_len"] = sum(len(h) for h in hyps_tok) / len(hyps_tok)
    metrics["avg_ref_len"] = sum(len(r) for r in refs_tok) / len(refs_tok)
    print({k: v for k, v in metrics.items() if not isinstance(v, dict)}, flush=True)
    print("bertscore", metrics["bertscore"], flush=True)
    out_dir = os.path.join(args.out_dir, args.name)
    save_json(metrics, os.path.join(out_dir, f"metrics_beam{args.beam}.json"))
    save_json({"sources": srcs_text, "hypotheses": hyps_text, "references": refs_text},
              os.path.join(out_dir, f"predictions_beam{args.beam}.json"))


if __name__ == "__main__":
    main()
