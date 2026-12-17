"""Seq2Seq models used in the experiment.

* ``Seq2SeqRNN``  - GRU encoder / GRU decoder, optionally with Bahdanau attention
                   (the attention variant is the bonus item).
* ``TransformerSeq2Seq`` - a from-scratch implementation of the original
                   Transformer (multi-head attention + FFN + residual + layer norm,
                   sinusoidal positional encoding); attention weights are exposed
                   for visualisation.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD = 0
BOS = 2
EOS = 3
NEG_INF = -1e9


# --------------------------------------------------------------------------- #
#                               RNN + attention                               #
# --------------------------------------------------------------------------- #
class EncoderRNN(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, num_layers: int,
                 dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.GRU(
            emb_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, src: torch.Tensor, src_len: torch.Tensor):
        emb = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(emb, src_len.cpu(), batch_first=True, enforce_sorted=True)
        outputs, hidden = self.rnn(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=src.size(1))
        return outputs, hidden


class BahdanauAttention(nn.Module):
    """Additive attention: score(h_t, h_s) = v^T tanh(W h_t + U h_s)."""

    def __init__(self, hidden_dim: int, enc_dim: int, attn_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.U = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor,
                src_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        energy = torch.tanh(self.W(dec_hidden).unsqueeze(1) + self.U(enc_outputs))
        scores = self.v(energy).squeeze(-1).masked_fill(src_mask, NEG_INF)
        attn = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn


class DecoderRNN(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, enc_dim: int,
                 num_layers: int, dropout: float, use_attention: bool, attn_dim: int = 256,
                 tie_weights: bool = True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.use_attention = use_attention
        self.rnn = nn.GRU(
            emb_dim + (enc_dim if use_attention else 0), hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = BahdanauAttention(hidden_dim, enc_dim, attn_dim) if use_attention else None
        self.out = nn.Linear(hidden_dim, vocab_size, bias=False)
        if tie_weights and emb_dim == hidden_dim:
            self.out.weight = self.embedding.weight

    def step(self, prev_tokens: torch.Tensor, hidden: torch.Tensor,
             enc_outputs: torch.Tensor, src_mask: torch.Tensor):
        emb = self.dropout(self.embedding(prev_tokens))
        if self.use_attention:
            context, attn = self.attention(hidden[-1], enc_outputs, src_mask)
            rnn_input = torch.cat([emb, context], dim=-1)
        else:
            attn = None
            rnn_input = emb
        output, hidden = self.rnn(rnn_input.unsqueeze(1), hidden)
        logits = self.out(self.dropout(output.squeeze(1)))
        return logits, hidden, attn


class Seq2SeqRNN(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, emb_dim: int = 256, hidden_dim: int = 512,
                 num_layers: int = 2, dropout: float = 0.3, use_attention: bool = False,
                 attn_dim: int = 256, tie_weights: bool = False):
        super().__init__()
        self.encoder = EncoderRNN(src_vocab, emb_dim, hidden_dim, num_layers, dropout)
        self.decoder = DecoderRNN(tgt_vocab, emb_dim, hidden_dim, hidden_dim, num_layers,
                                  dropout, use_attention, attn_dim, tie_weights)
        self.use_attention = use_attention
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def encode(self, src, src_len):
        enc_out, hidden = self.encoder(src, src_len)
        src_mask = src.eq(PAD)
        return enc_out, hidden, src_mask

    def forward(self, src, src_len, tgt_in, teacher_forcing: float = 1.0,
                collect_attention: bool = False):
        enc_out, hidden, src_mask = self.encode(src, src_len)
        B, T = tgt_in.shape
        logits = torch.zeros(B, T, self.tgt_vocab, device=src.device)
        attns = [] if collect_attention else None
        prev = tgt_in[:, 0]
        for t in range(T):
            out, hidden, attn = self.decoder.step(prev, hidden, enc_out, src_mask)
            logits[:, t] = out
            if collect_attention:
                attns.append(attn)
            if t + 1 < T:
                use_tf = torch.rand(1).item() < teacher_forcing
                prev = tgt_in[:, t + 1] if use_tf else out.argmax(-1)
        if collect_attention:
            return logits, enc_out, attns, src_mask
        return logits


# --------------------------------------------------------------------------- #
#                               Transformer                                   #
# --------------------------------------------------------------------------- #
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model, self.nhead, self.dk = d_model, nhead, d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor,
                attn_mask: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None,
                need_weights: bool = False):
        B, Tq, _ = query.shape
        Tk = key_value.size(1)
        q = self.q_proj(query).view(B, Tq, self.nhead, self.dk).transpose(1, 2)
        k = self.k_proj(key_value).view(B, Tk, self.nhead, self.dk).transpose(1, 2)
        v = self.v_proj(key_value).view(B, Tk, self.nhead, self.dk).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)
        if attn_mask is not None:
            scores = scores + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], NEG_INF)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        out = self.out_proj(out)
        return out, (attn if need_weights else None)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dim_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, dim_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_key_padding_mask, need_weights=False):
        attn_out, attn = self.self_attn(x, x, key_padding_mask=src_key_padding_mask,
                                        need_weights=need_weights)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, attn


class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, dim_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, tgt_key_padding_mask, src_key_padding_mask,
                need_weights=False):
        self_out, self_attn = self.self_attn(
            x, x, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask,
            need_weights=need_weights)
        x = self.norm1(x + self.dropout(self_out))
        cross_out, cross_attn = self.cross_attn(
            x, memory, key_padding_mask=src_key_padding_mask, need_weights=need_weights)
        x = self.norm2(x + self.dropout(cross_out))
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x, self_attn, cross_attn


class TransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 256, nhead: int = 8,
                 num_encoder_layers: int = 3, num_decoder_layers: int = 3,
                 dim_feedforward: int = 1024, dropout: float = 0.1, tie_weights: bool = True):
        super().__init__()
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD)
        # original Transformer: embeddings are scaled by sqrt(d_model), so they
        # must be initialised small (the nn.Embedding N(0,1) default would explode).
        for emb in (self.src_embed, self.tgt_embed):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                emb.weight[PAD].zero_()
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, nhead, dim_feedforward, dropout)
             for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, nhead, dim_feedforward, dropout)
             for _ in range(num_decoder_layers)])
        self.out = nn.Linear(d_model, tgt_vocab, bias=False)
        if tie_weights:
            self.out.weight = self.tgt_embed.weight
        self.d_model = d_model
        self.tgt_vocab = tgt_vocab

    def encode(self, src, src_key_padding_mask):
        x = self.pos_enc(self.src_embed(src) * math.sqrt(self.d_model))
        for layer in self.encoder_layers:
            x, _ = layer(x, src_key_padding_mask)
        return x

    @staticmethod
    def causal_mask(size: int, device) -> torch.Tensor:
        mask = torch.triu(torch.full((size, size), NEG_INF, device=device), diagonal=1)
        return mask.unsqueeze(0).unsqueeze(0)  # broadcast over batch & heads

    def decode(self, tgt_in, memory, src_key_padding_mask, collect_attention=False):
        tgt_key_padding_mask = tgt_in.eq(PAD)
        tgt_mask = self.causal_mask(tgt_in.size(1), tgt_in.device)
        x = self.pos_enc(self.tgt_embed(tgt_in) * math.sqrt(self.d_model))
        self_attns, cross_attns = [], []
        for layer in self.decoder_layers:
            x, sa, ca = layer(x, memory, tgt_mask, tgt_key_padding_mask,
                              src_key_padding_mask, need_weights=collect_attention)
            if collect_attention:
                self_attns.append(sa)
                cross_attns.append(ca)
        logits = self.out(x)
        if collect_attention:
            return logits, self_attns, cross_attns
        return logits

    def forward(self, src, src_len, tgt_in):
        src_key_padding_mask = src.eq(PAD)
        memory = self.encode(src, src_key_padding_mask)
        return self.decode(tgt_in, memory, src_key_padding_mask)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model_from_config(config: dict) -> nn.Module:
    """Instantiate a model from the dict stored in a checkpoint."""
    src_v, tgt_v = config["src_vocab_size"], config["tgt_vocab_size"]
    if config["model"] in ("rnn", "rnn_attn"):
        return Seq2SeqRNN(
            src_v, tgt_v, emb_dim=config["emb"], hidden_dim=config["hidden"],
            num_layers=config["layers"],
            dropout=config["dropout"] if config["dropout"] is not None else 0.3,
            use_attention=config["model"] == "rnn_attn", attn_dim=config["attn_dim"])
    return TransformerSeq2Seq(
        src_v, tgt_v, d_model=config["d_model"], nhead=config["nhead"],
        num_encoder_layers=config["enc_layers"], num_decoder_layers=config["dec_layers"],
        dim_feedforward=config["ffn"],
        dropout=config["dropout"] if config["dropout"] is not None else 0.1)


# --------------------------------------------------------------------------- #
#                                  Decoding                                   #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def greedy_decode_rnn(model: Seq2SeqRNN, src, src_len, max_len: int = 50):
    enc_out, hidden, src_mask = model.encode(src, src_len)
    B = src.size(0)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    eos = torch.full((B,), EOS, dtype=torch.long, device=src.device)
    for _ in range(max_len - 1):
        logits, hidden, _ = model.decoder.step(ys[:, -1], hidden, enc_out, src_mask)
        nxt = logits.argmax(-1)
        nxt = torch.where(finished, eos, nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        finished |= nxt.eq(EOS)
        if finished.all():
            break
    return ys[:, 1:]


@torch.no_grad()
def greedy_decode_transformer(model: TransformerSeq2Seq, src, src_len, max_len: int = 50):
    src_mask = src.eq(PAD)
    memory = model.encode(src, src_mask)
    B = src.size(0)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    eos = torch.full((B,), EOS, dtype=torch.long, device=src.device)
    for _ in range(max_len - 1):
        logits = model.decode(ys, memory, src_mask)
        nxt = logits[:, -1].argmax(-1)
        nxt = torch.where(finished, eos, nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        finished |= nxt.eq(EOS)
        if finished.all():
            break
    return ys[:, 1:]


def _length_penalty(lengths: torch.Tensor, alpha: float = 0.6):
    return ((5.0 + lengths) / 6.0) ** alpha


@torch.no_grad()
def beam_search_rnn(model: Seq2SeqRNN, src, src_len, beam: int = 4, max_len: int = 50):
    B = src.size(0)
    enc_out, hidden, src_mask = model.encode(src, src_len)
    enc_out = enc_out.repeat_interleave(beam, 0)
    src_mask = src_mask.repeat_interleave(beam, 0)
    hidden = hidden.repeat_interleave(beam, dim=1)
    V = model.tgt_vocab
    scores = torch.full((B, beam), NEG_INF, device=src.device)
    scores[:, 0] = 0.0
    seqs = torch.full((B * beam, 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(B * beam, dtype=torch.bool, device=src.device)
    for _ in range(max_len - 1):
        step_logits, hidden, _ = model.decoder.step(seqs[:, -1], hidden, enc_out, src_mask)
        logp = torch.log_softmax(step_logits, dim=-1)
        logp[finished] = NEG_INF
        logp[finished, EOS] = 0.0
        cand = scores.unsqueeze(-1) + logp.view(B, beam, V)
        topv, topi = cand.view(B, -1).topk(beam, dim=-1)
        beam_idx = topi // V
        tokens = topi % V
        scores = topv
        order = (torch.arange(B, device=src.device).unsqueeze(1) * beam + beam_idx).view(-1)
        hidden = hidden.index_select(1, order)
        enc_out = enc_out.index_select(0, order)
        src_mask = src_mask.index_select(0, order)
        seqs = seqs.index_select(0, order)
        finished = finished.index_select(0, order)
        seqs = torch.cat([seqs, tokens.view(-1, 1)], dim=1)
        finished |= tokens.view(-1).eq(EOS)
        if finished.view(B, beam).all(dim=1).all():
            break
    lengths = torch.full((B * beam,), seqs.size(1) - 1, dtype=torch.float, device=src.device)
    for i in range(seqs.size(0)):
        hits = (seqs[i, 1:] == EOS).nonzero(as_tuple=False)
        if len(hits):
            lengths[i] = hits[0].item() + 1
    final = scores.view(-1) / _length_penalty(lengths)
    best = final.view(B, beam).argmax(dim=1)
    out = []
    for b in range(B):
        seq = seqs[b * beam + best[b].item()].tolist()[1:]
        if EOS in seq:
            seq = seq[: seq.index(EOS)]
        out.append(seq)
    return out


@torch.no_grad()
def beam_search_transformer(model: TransformerSeq2Seq, src, src_len, beam: int = 4, max_len: int = 50):
    B = src.size(0)
    src_mask = src.eq(PAD)
    memory = model.encode(src, src_mask)
    memory = memory.repeat_interleave(beam, 0)
    src_mask = src_mask.repeat_interleave(beam, 0)
    V = model.tgt_vocab
    scores = torch.full((B, beam), NEG_INF, device=src.device)
    scores[:, 0] = 0.0
    seqs = torch.full((B * beam, 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(B * beam, dtype=torch.bool, device=src.device)
    for _ in range(max_len - 1):
        logits = model.decode(seqs, memory, src_mask)
        logp = torch.log_softmax(logits[:, -1], dim=-1)
        logp[finished] = NEG_INF
        logp[finished, EOS] = 0.0
        cand = scores.unsqueeze(-1) + logp.view(B, beam, V)
        topv, topi = cand.view(B, -1).topk(beam, dim=-1)
        beam_idx = topi // V
        tokens = topi % V
        scores = topv
        order = (torch.arange(B, device=src.device).unsqueeze(1) * beam + beam_idx).view(-1)
        memory = memory.index_select(0, order)
        src_mask = src_mask.index_select(0, order)
        seqs = seqs.index_select(0, order)
        finished = finished.index_select(0, order)
        seqs = torch.cat([seqs, tokens.view(-1, 1)], dim=1)
        finished |= tokens.view(-1).eq(EOS)
        if finished.view(B, beam).all(dim=1).all():
            break
    lengths = torch.full((B * beam,), seqs.size(1) - 1, dtype=torch.float, device=src.device)
    for i in range(seqs.size(0)):
        hits = (seqs[i, 1:] == EOS).nonzero(as_tuple=False)
        if len(hits):
            lengths[i] = hits[0].item() + 1
    final = scores.view(-1) / _length_penalty(lengths)
    best = final.view(B, beam).argmax(dim=1)
    out = []
    for b in range(B):
        seq = seqs[b * beam + best[b].item()].tolist()[1:]
        if EOS in seq:
            seq = seq[: seq.index(EOS)]
        out.append(seq)
    return out
