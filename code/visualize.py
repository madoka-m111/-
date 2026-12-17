"""Create all figures and analysis artefacts for the report.

* training curves / validation BLEU
* gradient-norm evolution (RNN vs Transformer)
* attention heatmaps (RNN Bahdanau attention vs Transformer cross-attention)
* generation process (token confidence + attention entropy)
* quantitative attention-alignment statistics and qualitative examples
"""
from __future__ import annotations

import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import PAD, BOS, EOS, build_data, tokenize
from models import build_model_from_config
from utils import load_json, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CKPT = os.path.join(ROOT, "checkpoints")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8

COLORS = {"rnn": "#4C72B0", "rnn_attn": "#55A868", "transformer": "#C44E52"}
LABELS = {"rnn": "RNN", "rnn_attn": "RNN+Attention", "transformer": "Transformer"}


def load_model(name: str, which: str = "best.pt"):
    ckpt = torch.load(os.path.join(CKPT, name, which), map_location="cpu")
    model = build_model_from_config(ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def load_history(name: str):
    return load_json(os.path.join(CKPT, name, "history.json"))


# --------------------------------------------------------------------------- #
def fig_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for name in ["rnn", "rnn_attn", "transformer"]:
        h = load_history(name)
        ep = [e["epoch"] for e in h["epochs"]]
        tr = [e["train_loss"] for e in h["epochs"]]
        va = [e["val_loss"] for e in h["epochs"]]
        bl = [e["val_bleu"] for e in h["epochs"]]
        axes[0].plot(ep, tr, "-o", ms=3, color=COLORS[name], label=f"{LABELS[name]} 训练")
        axes[0].plot(ep, va, "--o", ms=3, color=COLORS[name], alpha=0.65,
                     label=f"{LABELS[name]} 验证")
        axes[1].plot(ep, bl, "-o", ms=3.5, color=COLORS[name], label=LABELS[name])
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("(a) 训练 / 验证损失")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("验证集 BLEU-4")
    axes[1].set_title("(b) 验证集 BLEU-4")
    axes[1].grid(alpha=0.3)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_training_curves.png"), dpi=220)
    plt.close(fig)


def smooth(x, w=25):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    kernel = np.ones(w) / w
    return np.convolve(x, kernel, mode="valid")


def fig_grad_norm():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for name in ["rnn_attn", "transformer"]:
        d = np.load(os.path.join(CKPT, name, "grad_norms.npz"))
        steps, g = d["steps"], smooth(d["grad_norm"], 25)
        axes[0].plot(steps[len(steps) - len(g):], g, color=COLORS[name], label=LABELS[name])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("训练步数")
    axes[0].set_ylabel("梯度范数（滑动平均）")
    axes[0].set_title("(a) 总梯度范数")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(frameon=False)

    h = load_history("transformer")
    for i in range(3):
        key = f"enc_layer_{i}"
        arr = np.array(h["group_grad_norm"][key])
        axes[1].plot(arr[:, 0], arr[:, 1], color=plt.cm.Oranges(0.4 + 0.2 * i),
                     label=f"编码层 {i + 1}")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("训练步数")
    axes[1].set_title("(b) Transformer 编码层梯度", fontsize=8)
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(frameon=False, fontsize=7)

    h = load_history("rnn_attn")
    for key, lab in [("encoder", "编码器 GRU"), ("decoder", "解码器 GRU")]:
        arr = np.array(h["group_grad_norm"][key])
        axes[2].plot(arr[:, 0], arr[:, 1], label=lab)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("训练步数")
    axes[2].set_title("(c) RNN 编码/解码器梯度", fontsize=8)
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_grad_norm.png"), dpi=220)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def pick_examples(n=2):
    pred = load_json(os.path.join(CKPT, "transformer", "predictions_beam4.json"))
    chosen = []
    for i, (src, ref) in enumerate(zip(pred["sources"], pred["references"])):
        n_ref = len(ref.split())
        if 7 <= n_ref <= 11 and len(chosen) < n:
            chosen.append(i)
    return pred, chosen


def rnn_attention(model, src_ids, tgt_ids):
    src = torch.tensor([src_ids])
    src_len = torch.tensor([len(src_ids)])
    logits, enc_out, attns, mask = model(src, src_len, torch.tensor([tgt_ids[:-1]]),
                                         teacher_forcing=1.0, collect_attention=True)
    attn = torch.stack(attns).squeeze(1).detach().numpy()  # (T, S)
    return attn, logits[0].argmax(-1).tolist()


def transformer_attention(model, src_ids, tgt_ids):
    src = torch.tensor([src_ids])
    src_mask = src.eq(PAD)
    memory = model.encode(src, src_mask)
    logits, self_attn, cross_attn = model.decode(torch.tensor([tgt_ids[:-1]]), memory,
                                                 src_mask, collect_attention=True)
    # average heads, then average layers
    cross = torch.stack([a.mean(1)[0] for a in cross_attn]).mean(0).detach().numpy()
    return cross, logits[0].argmax(-1).tolist()


def fig_attention(src_vocab, tgt_vocab):
    pred, idxs = pick_examples(2)
    rnn, _ = load_model("rnn_attn")
    tr, _ = load_model("transformer")

    fig, axes = plt.subplots(len(idxs), 2, figsize=(7.2, 2.9 * len(idxs)))
    if len(idxs) == 1:
        axes = axes[None, :]
    for row, i in enumerate(idxs):
        src_text, ref_text = pred["sources"][i], pred["references"][i]
        src_tokens = tokenize(src_text)[:16]
        ref_tokens = tokenize(ref_text)[:16]
        src_ids = src_vocab.encode(src_tokens, add_bos=False, add_eos=True)
        tgt_ids = tgt_vocab.encode(ref_tokens, add_bos=True, add_eos=True)
        src_labels = src_tokens + ["<eos>"]
        tgt_labels = ref_tokens + ["<eos>"]

        a_rnn, _ = rnn_attention(rnn, src_ids, tgt_ids)
        a_tf, _ = transformer_attention(tr, src_ids, tgt_ids)
        for col, (mat, title) in enumerate([(a_rnn, "RNN+Attention（Bahdanau）"),
                                            (a_tf, "Transformer 编码器-解码器注意力")]):
            ax = axes[row, col]
            im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=float(mat.max()))
            ax.set_xticks(range(len(src_labels)))
            ax.set_xticklabels(src_labels, rotation=55, ha="right", fontsize=7)
            ax.set_yticks(range(len(tgt_labels)))
            ax.set_yticklabels(tgt_labels, fontsize=7)
            ax.set_title(f"{title}  例{row + 1}", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            if col == 0:
                ax.set_ylabel("生成的德语词", fontsize=8)
            ax.set_xlabel("英文源词", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_attention_heatmap.png"), dpi=220)
    plt.close(fig)
    return [pred["sources"][i] for i in idxs], [pred["references"][i] for i in idxs]


@torch.no_grad()
def greedy_trace_rnn(model, src_ids, max_len=30):
    src = torch.tensor([src_ids])
    src_len = torch.tensor([len(src_ids)])
    enc_out, hidden, mask = model.encode(src, src_len)
    ys = [BOS]
    probs, ents, toks = [], [], []
    for _ in range(max_len - 1):
        logits, hidden, attn = model.decoder.step(torch.tensor([ys[-1]]), hidden, enc_out, mask)
        p = torch.softmax(logits[0], -1)
        tok = int(p.argmax())
        probs.append(float(p[tok]))
        a = attn[0].clamp_min(1e-9)
        ents.append(float(-(a * a.log()).sum()))
        toks.append(tok)
        ys.append(tok)
        if tok == EOS:
            break
    return toks, probs, ents


@torch.no_grad()
def greedy_trace_transformer(model, src_ids, max_len=30):
    src = torch.tensor([src_ids])
    src_mask = src.eq(PAD)
    memory = model.encode(src, src_mask)
    ys = [BOS]
    probs, ents, toks = [], [], []
    for _ in range(max_len - 1):
        logits, _, cross = model.decode(torch.tensor([ys]), memory, src_mask,
                                        collect_attention=True)
        p = torch.softmax(logits[0, -1], -1)
        tok = int(p.argmax())
        probs.append(float(p[tok]))
        a = cross[-1][0].mean(0)[-1].clamp_min(1e-9)
        ents.append(float(-(a * a.log()).sum()))
        toks.append(tok)
        ys.append(tok)
        if tok == EOS:
            break
    return toks, probs, ents


def fig_generation(src_vocab, tgt_vocab):
    import sacrebleu
    pred = load_json(os.path.join(CKPT, "transformer", "predictions_beam4.json"))
    rnn_pred = load_json(os.path.join(CKPT, "rnn_attn", "predictions_beam4.json"))
    metric = sacrebleu.metrics.BLEU(effective_order=True)

    # pick a short sentence where the two models clearly differ (Transformer correct)
    best_i, best_gap = 0, -1e9
    for i, ref in enumerate(pred["references"]):
        if not 6 <= len(ref.split()) <= 9:
            continue
        s_tf = metric.sentence_score(pred["hypotheses"][i], [ref]).score
        s_rnn = metric.sentence_score(rnn_pred["hypotheses"][i], [ref]).score
        gap = s_tf - s_rnn
        if s_tf >= 70 and gap > best_gap:
            best_i, best_gap = i, gap
    i = best_i
    src_text = pred["sources"][i]
    src_ids = src_vocab.encode(tokenize(src_text), add_bos=False, add_eos=True)

    rnn, _ = load_model("rnn_attn")
    tr, _ = load_model("transformer")
    out = {}
    for name, model, trace in [("rnn_attn", rnn, greedy_trace_rnn),
                               ("transformer", tr, greedy_trace_transformer)]:
        toks, probs, ents = trace(model, src_ids)
        out[name] = {"tokens": ["<eos>" if t == EOS else tgt_vocab.decode([t], strip_specials=False)[0]
                                for t in toks],
                     "probs": probs, "attn_entropy": ents}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    names = ["rnn_attn", "transformer"]
    maxlen = max(len(out[n]["tokens"]) for n in names)
    mat = np.full((len(names), maxlen), np.nan)
    for r, name in enumerate(names):
        d = out[name]
        for j, p in enumerate(d["probs"]):
            mat[r, j] = p
    cmap = plt.cm.Blues.copy()
    cmap.set_bad("white")
    axes[0].imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for r, name in enumerate(names):
        d = out[name]
        for j, (tok, p) in enumerate(zip(d["tokens"], d["probs"])):
            label = tok if len(tok) <= 6 else tok[:5] + "…"
            axes[0].text(j, r, f"{label}\n{p:.2f}", ha="center", va="center", fontsize=5.2,
                         color="white" if p > 0.6 else "black")
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(["RNN+Attention", "Transformer"], fontsize=7)
    axes[0].set_xticks(range(maxlen))
    axes[0].set_xlabel("解码步")
    axes[0].set_title("(a) 逐词生成概率")
    axes[0].set_ylim(-0.5, len(names) - 0.5)

    for name in names:
        d = out[name]
        axes[1].plot(range(len(d["attn_entropy"])), d["attn_entropy"], "-o", ms=3,
                     color=COLORS[name], label=LABELS[name])
    axes[1].set_xlabel("解码步")
    axes[1].set_ylabel("注意力分布熵 (nats)")
    axes[1].set_title("(b) 注意力聚焦程度")
    axes[1].grid(alpha=0.3)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_generation.png"), dpi=220)
    plt.close(fig)
    out["source"] = src_text
    out["reference"] = pred["references"][i]
    save_json(out, os.path.join(FIG, "generation_trace.json"))


# --------------------------------------------------------------------------- #
def alignment_stats(src_vocab, tgt_vocab, max_examples=100):
    pred = load_json(os.path.join(CKPT, "transformer", "predictions_beam4.json"))
    rnn, _ = load_model("rnn_attn")
    tr, _ = load_model("transformer")
    stats = {k: {"entropy": [], "entropy_norm": [], "diag_mass": [], "max_prob": []}
             for k in ["rnn_attn", "transformer"]}

    for start in range(0, min(max_examples, len(pred["sources"])), 8):
        batch = range(start, min(start + 8, max_examples))
        src_lists, tgt_lists = [], []
        for i in batch:
            src_lists.append(src_vocab.encode(tokenize(pred["sources"][i]), add_eos=True))
            tgt_lists.append(tgt_vocab.encode(tokenize(pred["references"][i]),
                                              add_bos=True, add_eos=True))
        max_s = max(len(s) for s in src_lists)
        max_t = max(len(t) - 1 for t in tgt_lists)
        src = torch.full((len(src_lists), max_s), PAD, dtype=torch.long)
        for k, s in enumerate(src_lists):
            src[k, :len(s)] = torch.tensor(s)
        tgt_in = torch.full((len(tgt_lists), max_t), PAD, dtype=torch.long)
        tgt_out = torch.full((len(tgt_lists), max_t), PAD, dtype=torch.long)
        for k, t in enumerate(tgt_lists):
            tgt_in[k, :len(t) - 1] = torch.tensor(t[:-1])
            tgt_out[k, :len(t) - 1] = torch.tensor(t[1:])

        with torch.no_grad():
            _, _, attns, _ = rnn(src, torch.tensor([len(s) for s in src_lists]), tgt_in,
                                 teacher_forcing=1.0, collect_attention=True)
            a_rnn = torch.stack(attns)  # (T, B, S)
            src_mask = src.eq(PAD)
            memory = tr.encode(src, src_mask)
            _, _, cross = tr.decode(tgt_in, memory, src_mask, collect_attention=True)
            a_tf = torch.stack([a.mean(1) for a in cross]).mean(0)  # (B, T, S)

        for b, (s, t) in enumerate(zip(src_lists, tgt_lists)):
            S = len(s)
            for T in range(len(t) - 1):
                if tgt_out[b, T].item() == PAD:
                    continue
                for key, mat in [("rnn_attn", a_rnn[T, b, :S]),
                                 ("transformer", a_tf[b, T, :S])]:
                    p = mat.detach().numpy().astype(np.float64)
                    p = np.clip(p, 1e-12, None)
                    p = p / p.sum()
                    h = float(-(p * np.log(p)).sum())
                    stats[key]["entropy"].append(h)
                    stats[key]["entropy_norm"].append(h / math.log(S))
                    expected = T * S / max(len(t) - 1, 1)
                    lo, hi = int(math.floor(expected)) - 1, int(math.ceil(expected)) + 1
                    stats[key]["diag_mass"].append(float(p[max(lo, 0):min(hi + 1, S)].sum()))
                    stats[key]["max_prob"].append(float(p.max()))

    summary = {"n_positions": len(stats["rnn_attn"]["entropy"])}
    for k, v in stats.items():
        summary[k] = {m: float(np.mean(x)) for m, x in v.items()}
    save_json(summary, os.path.join(FIG, "attention_stats.json"))
    return summary


def qualitative_examples():
    """Pick one architecture-gap example, one attention-gain example and one
    common failure case for the qualitative table."""
    preds = {name: load_json(os.path.join(CKPT, name, "predictions_beam4.json"))
             for name in ["rnn", "rnn_attn", "transformer"]}
    import sacrebleu
    metric = sacrebleu.metrics.BLEU(effective_order=True)
    rows = []
    for i in range(len(preds["transformer"]["hypotheses"])):
        ref = preds["transformer"]["references"][i]
        if len(ref.split()) > 13:
            continue
        row = {"source": preds["transformer"]["sources"][i], "reference": ref}
        for name in preds:
            row[name] = preds[name]["hypotheses"][i]
        scores = {name: metric.sentence_score(row[name], [ref]).score for name in preds}
        row["bleu"] = scores
        rows.append(row)

    used = []
    e1 = max(rows, key=lambda r: r["bleu"]["transformer"] - r["bleu"]["rnn"])
    used.append(e1)
    cands = [r for r in rows if r is not e1 and r["bleu"]["rnn_attn"] > r["bleu"]["rnn"] + 20]
    e2 = max(cands, key=lambda r: r["bleu"]["rnn_attn"] - r["bleu"]["rnn"]) if cands else e1
    used.append(e2)
    cands = [r for r in rows if r is not e1 and r is not e2 and max(r["bleu"].values()) < 15]
    e3 = min(cands, key=lambda r: max(r["bleu"].values())) if cands else rows[-1]
    used.append(e3)
    save_json(used, os.path.join(FIG, "qualitative_examples.json"))
    return used


def main():
    (src_vocab, tgt_vocab), _, _ = build_data(
        os.path.join(ROOT, "data"), os.path.join(CKPT, "vocab"), batch_size=128)
    fig_training_curves()
    fig_grad_norm()
    fig_attention(src_vocab, tgt_vocab)
    fig_generation(src_vocab, tgt_vocab)
    print("attention stats:", alignment_stats(src_vocab, tgt_vocab))
    qualitative_examples()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
