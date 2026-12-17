"""Train one Seq2Seq model on Multi30k (CPU friendly).

Examples
--------
python train.py --model rnn
python train.py --model rnn_attn
python train.py --model transformer
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import PAD, build_data
from models import (Seq2SeqRNN, TransformerSeq2Seq, count_parameters,
                    greedy_decode_rnn, greedy_decode_transformer)
from utils import corpus_bleu, save_json, set_seed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["rnn", "rnn_attn", "transformer"], default="rnn")
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--out-dir", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-len", type=int, default=50)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--threads", type=int, default=20)

    # RNN
    p.add_argument("--emb", type=int, default=256)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--attn-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=None)

    # Transformer
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--enc-layers", type=int, default=3)
    p.add_argument("--dec-layers", type=int, default=3)
    p.add_argument("--ffn", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=400)

    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    return p.parse_args()


def build_model(args, src_vocab: int, tgt_vocab: int):
    if args.model in ("rnn", "rnn_attn"):
        dropout = args.dropout if args.dropout is not None else 0.3
        return Seq2SeqRNN(src_vocab, tgt_vocab, emb_dim=args.emb, hidden_dim=args.hidden,
                          num_layers=args.layers, dropout=dropout,
                          use_attention=(args.model == "rnn_attn"), attn_dim=args.attn_dim)
    dropout = args.dropout if args.dropout is not None else 0.1
    return TransformerSeq2Seq(src_vocab, tgt_vocab, d_model=args.d_model, nhead=args.nhead,
                              num_encoder_layers=args.enc_layers,
                              num_decoder_layers=args.dec_layers,
                              dim_feedforward=args.ffn, dropout=dropout)


def param_groups(model: nn.Module, model_name: str):
    groups: Dict[str, List[nn.Parameter]] = {}
    if model_name in ("rnn", "rnn_attn"):
        groups["encoder"] = list(model.encoder.parameters())
        groups["decoder"] = list(model.decoder.parameters())
    else:
        groups["embedding"] = (list(model.src_embed.parameters()) +
                               list(model.tgt_embed.parameters()) +
                               list(model.out.parameters()))
        for i, layer in enumerate(model.encoder_layers):
            groups[f"enc_layer_{i}"] = list(layer.parameters())
        for i, layer in enumerate(model.decoder_layers):
            groups[f"dec_layer_{i}"] = list(layer.parameters())
    return groups


def grad_group_norms(groups) -> Dict[str, float]:
    out = {}
    for name, params in groups.items():
        sq = 0.0
        for p in params:
            if p.grad is not None:
                sq += float(p.grad.detach().pow(2).sum().item())
        out[name] = math.sqrt(sq)
    return out


def total_grad_norm(model: nn.Module) -> float:
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum().item())
    return math.sqrt(sq)


def decode_batch(model, model_name: str, src, src_len, max_len: int):
    if model_name in ("rnn", "rnn_attn"):
        return greedy_decode_rnn(model, src, src_len, max_len)
    return greedy_decode_transformer(model, src, src_len, max_len)


def validate(model, model_name, loader, criterion, tgt_vocab, max_len):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    hyps, refs = [], []
    with torch.no_grad():
        for src, src_len, tgt_in, tgt_out in loader:
            logits = model(src, src_len, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            mask = tgt_out.ne(PAD)
            total_loss += float(loss.item()) * int(mask.sum().item())
            total_tokens += int(mask.sum().item())
            ids = decode_batch(model, model_name, src, src_len, max_len)
            hyps.extend([" ".join(tgt_vocab.decode(row)) for row in ids.tolist()])
            refs.extend([" ".join(tgt_vocab.decode(row)) for row in tgt_out.tolist()])
    bleu = corpus_bleu(hyps, refs, 4) if hyps else 0.0
    return total_loss / max(total_tokens, 1), bleu


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    name = args.model
    out_dir = os.path.join(args.out_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    (src_vocab, tgt_vocab), (train_loader, val_loader, _), meta = build_data(
        args.data_dir, os.path.join(args.out_dir, "vocab"), batch_size=args.batch_size,
        max_len=args.max_len, seed=args.seed, max_train=args.max_train)

    model = build_model(args, len(src_vocab), len(tgt_vocab))
    n_params = count_parameters(model)
    lr = args.lr
    if lr is None:
        lr = 1e-3 if args.model != "transformer" else 7e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)

    total_steps = args.epochs * len(train_loader)
    if args.model == "transformer":
        def lr_lambda(step):
            step = max(step + 1, 1)
            return min(step / args.warmup, math.sqrt(args.warmup / step))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-5)

    config = vars(args).copy()
    config.update(meta)
    config["name"] = name
    config["n_params"] = n_params
    save_json(config, os.path.join(out_dir, "config.json"))
    print(f"[{name}] params={n_params/1e6:.2f}M steps/epoch={len(train_loader)} "
          f"train={meta['train_size']} val={meta['val_size']}", flush=True)

    groups = param_groups(model, args.model)
    history = {"epochs": [], "steps": [], "grad_norm": [], "group_grad_norm": {},
               "train_time": 0.0, "n_params": n_params, "config": config}
    history["group_grad_norm"] = {k: [] for k in groups}
    step_counter = 0
    best_bleu = -1.0
    best_epoch = -1
    t_start = time.time()
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss, seen_tokens = 0.0, 0
        for src, src_len, tgt_in, tgt_out in train_loader:
            optimizer.zero_grad()
            logits = model(src, src_len, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            loss.backward()

            gnorm = total_grad_norm(model)
            history["steps"].append(step_counter)
            history["grad_norm"].append(gnorm)
            if step_counter % 10 == 0:
                norms = grad_group_norms(groups)
                for k, v in norms.items():
                    history["group_grad_norm"][k].append([step_counter, v])

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            if args.model == "transformer":
                scheduler.step()
            step_counter += 1

            mask = tgt_out.ne(PAD)
            running_loss += float(loss.item()) * int(mask.sum().item())
            seen_tokens += int(mask.sum().item())
            if step_counter % 20 == 0:
                print(f"  step {step_counter:4d}/{total_steps} loss {loss.item():.3f} "
                      f"gnorm {gnorm:.2f} {time.time() - t0:.0f}s", flush=True)

        train_loss = running_loss / max(seen_tokens, 1)
        t_train = time.time() - t0
        t_val0 = time.time()
        val_loss, val_bleu = validate(model, args.model, val_loader, criterion, tgt_vocab,
                                      args.max_len)
        t_val = time.time() - t_val0
        if args.model != "transformer":
            scheduler.step(val_loss)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        history["epochs"].append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_bleu": val_bleu, "time_sec": elapsed, "train_time_sec": t_train,
            "val_time_sec": t_val, "lr": cur_lr,
        })
        print(f"[{name}] epoch {epoch:02d} train {train_loss:.4f} val {val_loss:.4f} "
              f"valBLEU {val_bleu:.2f} lr {cur_lr:.2e} {elapsed:.0f}s", flush=True)
        if val_bleu > best_bleu:
            best_bleu, best_epoch = val_bleu, epoch
            torch.save({"model_state": model.state_dict(), "config": config,
                        "epoch": epoch, "val_bleu": val_bleu},
                       os.path.join(out_dir, "best.pt"))
        torch.save({"model_state": model.state_dict(), "config": config,
                    "epoch": epoch, "val_bleu": val_bleu}, os.path.join(out_dir, "last.pt"))
        save_json(history, os.path.join(out_dir, "history.json"))
        if epoch - best_epoch >= args.patience:
            print(f"[{name}] early stop at epoch {epoch}", flush=True)
            break

    history["train_time"] = time.time() - t_start
    history["best_epoch"] = best_epoch
    history["best_val_bleu"] = best_bleu
    save_json(history, os.path.join(out_dir, "history.json"))
    np.savez_compressed(os.path.join(out_dir, "grad_norms.npz"),
                        steps=np.array(history["steps"]),
                        grad_norm=np.array(history["grad_norm"]))
    print(f"[{name}] done in {history['train_time']/60:.1f} min, best val BLEU "
          f"{best_bleu:.2f} @ epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
