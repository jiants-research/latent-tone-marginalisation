"""
Generate figures and analysis tables for the Pichon->Essono transliteration study.

This script trains/evaluates baselines and a GRU+attn seq2seq model, adds beam/CHD
variants, and writes metrics/plots to an output folder.
"""

import argparse
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datetime import datetime
import hashlib
import json
import sys
from collections import defaultdict, Counter

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def clean_text(s: str) -> str:
    s = "" if pd.isna(s) else str(s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def edit_distance(a: str, b: str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def cer(pred: str, ref: str) -> float:
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(pred, ref) / len(ref)


def strip_diacritics(s: str) -> str:
    import unicodedata

    s_nfd = unicodedata.normalize("NFD", s)
    s_nfd = "".join(ch for ch in s_nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", s_nfd)


def diacritics_only(s: str) -> str:
    import unicodedata

    s_nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s_nfd if unicodedata.category(ch) == "Mn")


def der(pred: str, ref: str) -> float:
    """Diacritic Error Rate: edit distance over combining marks only."""
    d_pred = diacritics_only(pred)
    d_ref = diacritics_only(ref)
    denom = max(1, len(d_ref))
    return edit_distance(d_pred, d_ref) / denom


def base_and_marks(s: str) -> List[Tuple[str, str]]:
    import unicodedata

    out = []
    s_nfd = unicodedata.normalize("NFD", s)
    i = 0
    while i < len(s_nfd):
        ch = s_nfd[i]
        if unicodedata.category(ch) == "Mn":
            if out:
                out[-1] = (out[-1][0], out[-1][1] + ch)
            i += 1
            continue
        j = i + 1
        marks = ""
        while j < len(s_nfd) and unicodedata.category(s_nfd[j]) == "Mn":
            marks += s_nfd[j]
            j += 1
        out.append((ch, marks))
        i = j
    return out


def tone_accuracy(pred: str, ref: str) -> float:
    """Per-position diacritic accuracy, measured only on positions with diacritics in ref."""
    pred_bm = base_and_marks(pred)
    ref_bm = base_and_marks(ref)
    total = sum(len(m) for _, m in ref_bm)
    if total == 0:
        return 1.0

    if len(pred_bm) != len(ref_bm):
        return 0.0

    correct = 0
    for (bp, mp), (br, mr) in zip(pred_bm, ref_bm):
        if bp != br:
            continue
        if mp == mr:
            correct += len(mr)
    return correct / total if total > 0 else 1.0


def evaluate_predictions(preds: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
    em = np.mean([p == r for p, r in zip(preds, refs)])
    cers = np.array([cer(p, r) for p, r in zip(preds, refs)], dtype=np.float32)
    eds = np.array([edit_distance(p, r) for p, r in zip(preds, refs)], dtype=np.int32)
    ders = np.array([der(p, r) for p, r in zip(preds, refs)], dtype=np.float32)
    tone_accs = np.array([tone_accuracy(p, r) for p, r in zip(preds, refs)], dtype=np.float32)
    return {
        "exact_match": float(em),
        "cer_mean": float(cers.mean()),
        "cer_median": float(np.median(cers)),
        "der_mean": float(ders.mean()),
        "tone_acc": float(tone_accs.mean()),
        "edit_dist_mean": float(eds.mean()),
        "edit_dist_median": float(np.median(eds)),
        "pct_ed_le_1": float(np.mean(eds <= 1)),
        "pct_ed_le_2": float(np.mean(eds <= 2)),
        "_eds": eds,
    }


def bootstrap_ci(preds: Sequence[str], refs: Sequence[str], n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(preds)
    idxs = rng.integers(0, n, size=(n_boot, n))

    preds_arr = np.array(preds, dtype=object)
    refs_arr = np.array(refs, dtype=object)

    ems = np.mean(preds_arr[idxs] == refs_arr[idxs], axis=1).astype(np.float32)
    cers = np.empty(n_boot, dtype=np.float32)
    for b in range(n_boot):
        ii = idxs[b]
        cers[b] = np.mean([cer(preds[i], refs[i]) for i in ii])

    return {
        "exact_match_ci95_low": float(np.quantile(ems, 0.025)),
        "exact_match_ci95_high": float(np.quantile(ems, 0.975)),
        "cer_ci95_low": float(np.quantile(cers, 0.025)),
        "cer_ci95_high": float(np.quantile(cers, 0.975)),
    }


def ensure_outdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def maybe_git_hash() -> str:
    try:
        import subprocess

        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "N/A"


# ---------------------------------------------------------------------------
# Dataset + vocab
# ---------------------------------------------------------------------------
def load_pairs(csv_path: Path) -> List[Tuple[str, str]]:
    df = pd.read_csv(csv_path)
    cols = [c.lower() for c in df.columns]

    # Prefer explicit column names if present (case-insensitive)
    if "pichon" in cols and "essono" in cols:
        source_col = df.columns[cols.index("pichon")]
        target_col = df.columns[cols.index("essono")]
    elif df.shape[1] == 2:
        # Fallback to the first as source, second as target
        source_col, target_col = df.columns[:2]
    else:
        source_col, target_col = df.columns[0], df.columns[1]

    pairs = [(clean_text(a), clean_text(b)) for a, b in zip(df[source_col], df[target_col])]
    pairs = [(a, b) for a, b in pairs if a != "" and b != ""]
    return pairs


def train_dev_test_split(pairs, train_frac=0.8, dev_frac=0.1, seed=42):
    rng = random.Random(seed)
    pairs = pairs[:]
    rng.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_frac)
    n_dev = int(n * dev_frac)
    train = pairs[:n_train]
    dev = pairs[n_train : n_train + n_dev]
    test = pairs[n_train + n_dev :]
    return train, dev, test


def build_char_vocab(pairs_all):
    chars = set()
    for src, tgt in pairs_all:
        chars.update(list(src))
        chars.update(list(tgt))
    itos = SPECIALS + sorted(chars)
    stoi = {ch: i for i, ch in enumerate(itos)}
    return stoi, itos


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def predict_identity(pairs_split):
    preds = [src for src, _ in pairs_split]
    refs = [tgt for _, tgt in pairs_split]
    return preds, refs


def learn_rewrite_rules(train_pairs, max_ngram=3, max_rules=300):
    from collections import Counter

    counts = Counter()
    for src, tgt in train_pairs:
        i = 0
        while i < min(len(src), len(tgt)):
            if src[i] != tgt[i]:
                for n in range(1, max_ngram + 1):
                    s_chunk = src[i : i + n]
                    t_chunk = tgt[i : i + n]
                    if s_chunk and t_chunk:
                        counts[(s_chunk, t_chunk)] += 1
                for n1 in range(1, max_ngram + 1):
                    for n2 in range(1, max_ngram + 1):
                        s_chunk = src[i : i + n1]
                        t_chunk = tgt[i : i + n2]
                        if s_chunk and t_chunk:
                            counts[(s_chunk, t_chunk)] += 1
            i += 1

    rules = [(s, t, c) for (s, t), c in counts.items() if s != t]
    rules.sort(key=lambda x: (x[2], len(x[0])), reverse=True)

    best = {}
    for s, t, c in rules:
        if s not in best:
            best[s] = (t, c)
        if len(best) >= max_rules:
            break

    final_rules = [(s, best[s][0], best[s][1]) for s in best]
    final_rules.sort(key=lambda x: len(x[0]), reverse=True)
    return final_rules


def apply_rules(src: str, rules):
    out = src
    for s, t, _ in rules:
        out = out.replace(s, t)
    return out


def predict_rules(pairs_split, rules):
    preds = [apply_rules(src, rules) for src, _ in pairs_split]
    refs = [tgt for _, tgt in pairs_split]
    return preds, refs


def align_ops(src: str, tgt: str):
    n, m = len(src), len(tgt)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
        bt[i][0] = ("del", src[i - 1], "") if i > 0 else None
    for j in range(m + 1):
        dp[0][j] = j
        bt[0][j] = ("ins", "", tgt[j - 1]) if j > 0 else None

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if src[i - 1] == tgt[j - 1] else 1
            cand = [
                (dp[i - 1][j] + 1, ("del", src[i - 1], "")),
                (dp[i][j - 1] + 1, ("ins", "", tgt[j - 1])),
                (dp[i - 1][j - 1] + cost, ("sub", src[i - 1], tgt[j - 1])),
            ]
            dp[i][j], bt[i][j] = min(cand, key=lambda x: x[0])

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        ops.append(op)
        if op[0] == "sub":
            i -= 1
            j -= 1
        elif op[0] == "del":
            i -= 1
        else:
            j -= 1
    ops.reverse()
    return ops


def learn_char_map(train_pairs, min_support=2):
    from collections import Counter, defaultdict

    counts = defaultdict(Counter)
    for src, tgt in train_pairs:
        for op, a, b in align_ops(src, tgt):
            if op == "sub":
                counts[a][b] += 1
            elif op == "del":
                counts[a][""] += 1

    mapping = {}
    for a, ctr in counts.items():
        total = sum(ctr.values())
        if total < min_support:
            continue
        best_b, best_c = None, -1
        for b, c in ctr.items():
            if c > best_c:
                best_b, best_c = b, c
            elif c == best_c:
                if best_b == "" and b != "":
                    best_b = b
                elif b == a and best_b != a:
                    best_b = b
        mapping[a] = best_b
    return mapping


def apply_char_map(src: str, mapping: dict):
    out = []
    for ch in src:
        if ch in mapping:
            mapped = mapping[ch]
            if mapped != "":
                out.append(mapped)
        else:
            out.append(ch)
    return "".join(out)


def predict_char_map(pairs_split, mapping):
    preds = [apply_char_map(src, mapping) for src, _ in pairs_split]
    refs = [tgt for _, tgt in pairs_split]
    return preds, refs


# ---------------------------------------------------------------------------
# Neural model
# ---------------------------------------------------------------------------
def build_loaders(train_pairs, dev_pairs, test_pairs, stoi, batch=32):
    PAD = stoi["<pad>"]
    BOS = stoi["<s>"]
    EOS = stoi["</s>"]
    UNK = stoi["<unk>"]

    def encode(s: str, add_bos_eos: bool):
        ids = [stoi.get(ch, UNK) for ch in s]
        if add_bos_eos:
            return [BOS] + ids + [EOS]
        return ids

    class TranslitDataset(Dataset):
        def __init__(self, pairs_split):
            self.data = pairs_split

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            src, tgt = self.data[idx]
            return {
                "src": torch.tensor(encode(src, add_bos_eos=True), dtype=torch.long),
                "tgt": torch.tensor(encode(tgt, add_bos_eos=True), dtype=torch.long),
                "src_text": src,
                "tgt_text": tgt,
            }

    def collate_fn(batch):
        srcs = [b["src"] for b in batch]
        tgts = [b["tgt"] for b in batch]
        src_lens = torch.tensor([len(x) for x in srcs], dtype=torch.long)
        tgt_lens = torch.tensor([len(x) for x in tgts], dtype=torch.long)

        src_pad = nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=PAD)
        tgt_pad = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=PAD)

        return {
            "src_ids": src_pad,
            "tgt_ids": tgt_pad,
            "src_lens": src_lens,
            "tgt_lens": tgt_lens,
            "src_text": [b["src_text"] for b in batch],
            "tgt_text": [b["tgt_text"] for b in batch],
        }

    train_ds = TranslitDataset(train_pairs)
    dev_ds = TranslitDataset(dev_pairs)
    test_ds = TranslitDataset(test_pairs)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_ds, batch_size=batch * 2, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch * 2, shuffle=False, collate_fn=collate_fn)
    return train_loader, dev_loader, test_loader, PAD, BOS, EOS, encode


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W = nn.Linear(enc_dim, attn_dim, bias=False)
        self.U = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, enc_out, enc_mask, dec_h):
        score = self.v(torch.tanh(self.W(enc_out) + self.U(dec_h).unsqueeze(1))).squeeze(-1)
        score = score.masked_fill(enc_mask == 0, -1e9)
        attn = torch.softmax(score, dim=-1)
        ctx = torch.bmm(attn.unsqueeze(1), enc_out).squeeze(1)
        return ctx, attn


class Seq2SeqGRU(nn.Module):
    def __init__(self, vocab_size, pad_idx, bos_idx, eos_idx, emb=128, hid=256, attn_dim=128):
        super().__init__()
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx

        self.emb = nn.Embedding(vocab_size, emb, padding_idx=pad_idx)
        self.enc = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.dec = nn.GRU(emb + 2 * hid, hid, batch_first=True)
        self.attn = BahdanauAttention(enc_dim=2 * hid, dec_dim=hid, attn_dim=attn_dim)
        self.proj = nn.Linear(hid + 2 * hid, vocab_size)

    def forward(self, src_ids, src_lens, tgt_ids):
        B, _ = src_ids.shape
        src_emb = self.emb(src_ids)

        packed = nn.utils.rnn.pack_padded_sequence(src_emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        enc_packed, _ = self.enc(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_packed, batch_first=True)
        enc_mask = (src_ids != self.pad_idx).to(enc_out.device)

        dec_in = tgt_ids[:, :-1]
        dec_emb = self.emb(dec_in)

        h = torch.zeros(1, B, self.dec.hidden_size, device=enc_out.device)
        logits = []
        for t in range(dec_emb.size(1)):
            ctx, _ = self.attn(enc_out, enc_mask, h.squeeze(0))
            x = torch.cat([dec_emb[:, t, :], ctx], dim=-1).unsqueeze(1)
            out, h = self.dec(x, h)
            step = torch.cat([out.squeeze(1), ctx], dim=-1)
            logits.append(self.proj(step))

        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def greedy_decode(self, src_ids, src_lens, max_len=64):
        B = src_ids.size(0)
        src_emb = self.emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(src_emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        enc_packed, _ = self.enc(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_packed, batch_first=True)
        enc_mask = (src_ids != self.pad_idx).to(enc_out.device)

        h = torch.zeros(1, B, self.dec.hidden_size, device=enc_out.device)
        cur = torch.full((B,), self.bos_idx, dtype=torch.long, device=enc_out.device)

        out_ids = []
        for _ in range(max_len):
            dec_emb = self.emb(cur).unsqueeze(1)
            ctx, _ = self.attn(enc_out, enc_mask, h.squeeze(0))
            x = torch.cat([dec_emb.squeeze(1), ctx], dim=-1).unsqueeze(1)
            out, h = self.dec(x, h)
            step = torch.cat([out.squeeze(1), ctx], dim=-1)
            logit = self.proj(step)
            cur = torch.argmax(logit, dim=-1)
            out_ids.append(cur)
        return torch.stack(out_ids, dim=1)

    @torch.no_grad()
    def beam_decode_topk(self, src_ids, src_len, itos, beam_size=5, topk=5, max_len=64):
        """Beam search for a single example, returns list[(text, score)]."""
        device = src_ids.device
        src_emb = self.emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(src_emb, src_len.cpu(), batch_first=True, enforce_sorted=False)
        enc_packed, _ = self.enc(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_packed, batch_first=True)
        enc_mask = (src_ids != self.pad_idx).to(enc_out.device)

        h0 = torch.zeros(1, 1, self.dec.hidden_size, device=device)
        beams = [([self.bos_idx], 0.0, h0)]
        finished = []

        for _ in range(max_len):
            new_beams = []
            for seq, score, h in beams:
                cur = torch.tensor([seq[-1]], device=device)
                if cur.item() == self.eos_idx:
                    finished.append((seq, score))
                    continue
                dec_emb = self.emb(cur).unsqueeze(1)
                ctx, _ = self.attn(enc_out, enc_mask, h.squeeze(0))
                x = torch.cat([dec_emb.squeeze(1), ctx], dim=-1).unsqueeze(1)
                out, h_new = self.dec(x, h)
                step = torch.cat([out.squeeze(1), ctx], dim=-1)
                logit = self.proj(step)
                logp = torch.log_softmax(logit, dim=-1).squeeze(0)
                top_vals, top_idx = torch.topk(logp, beam_size)
                for v, idx in zip(top_vals.tolist(), top_idx.tolist()):
                    new_seq = seq + [idx]
                    new_beams.append((new_seq, score + v, h_new))
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]
            if not beams:
                break

        finished.extend(beams)
        finished.sort(key=lambda x: x[1], reverse=True)

        def ids_to_text(ids: List[int]) -> str:
            out = []
            for i in ids:
                if i == self.eos_idx:
                    break
                if i in (self.bos_idx, self.pad_idx):
                    continue
                out.append(itos[i])
            return "".join(out)

        out_list = []
        for entry in finished:
            if len(entry) == 3:
                seq, score, _ = entry
            else:
                seq, score = entry
            out_list.append((ids_to_text(seq), score))
        return out_list[:topk]

    @torch.no_grad()
    def beam_decode_constrained(self, src_ids, src_len, itos, skeleton: str, beam_size=5, max_len=64):
        """
        Beam search with hard skeleton constraint: strip_diacritics(output) must equal `skeleton`.
        """
        device = src_ids.device
        src_emb = self.emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(src_emb, src_len.cpu(), batch_first=True, enforce_sorted=False)
        enc_packed, _ = self.enc(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_packed, batch_first=True)
        enc_mask = (src_ids != self.pad_idx).to(enc_out.device)

        h0 = torch.zeros(1, 1, self.dec.hidden_size, device=device)
        beams = [([self.bos_idx], 0.0, h0, "")]  # seq, score, state, skeleton_so_far
        finished = []

        for _ in range(max_len):
            new_beams = []
            for seq, score, h, skel_so_far in beams:
                cur = torch.tensor([seq[-1]], device=device)
                if cur.item() == self.eos_idx:
                    if skel_so_far == skeleton:
                        finished.append((seq, score))
                    continue
                dec_emb = self.emb(cur).unsqueeze(1)
                ctx, _ = self.attn(enc_out, enc_mask, h.squeeze(0))
                x = torch.cat([dec_emb.squeeze(1), ctx], dim=-1).unsqueeze(1)
                out, h_new = self.dec(x, h)
                step = torch.cat([out.squeeze(1), ctx], dim=-1)
                logit = self.proj(step)
                logp = torch.log_softmax(logit, dim=-1).squeeze(0)
                top_vals, top_idx = torch.topk(logp, beam_size)
                for v, idx in zip(top_vals.tolist(), top_idx.tolist()):
                    new_seq = seq + [idx]
                    # update skeleton-so-far
                    ch = itos[idx]
                    if idx in (self.bos_idx, self.pad_idx, self.eos_idx):
                        new_skel = skel_so_far
                    else:
                        new_skel = skel_so_far + strip_diacritics(ch)
                    # prune if skeleton prefix violated
                    if not skeleton.startswith(new_skel):
                        continue
                    if len(new_skel) > len(skeleton):
                        continue
                    new_beams.append((new_seq, score + v, h_new, new_skel))
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]
            if not beams:
                break

        finished.extend([(seq, score) for seq, score, _, sk in beams if sk == skeleton])
        finished.sort(key=lambda x: x[1], reverse=True)

        def ids_to_text(ids: List[int]) -> str:
            out = []
            for i in ids:
                if i == self.eos_idx:
                    break
                if i in (self.bos_idx, self.pad_idx):
                    continue
                out.append(itos[i])
            return "".join(out)

        if not finished:
            return ""
        best_seq, _ = finished[0]
        return ids_to_text(best_seq)


def ids_to_text(ids: List[int], bos_idx: int, eos_idx: int, pad_idx: int, itos: List[str]) -> str:
    out = []
    for i in ids:
        if i == eos_idx:
            break
        if i in (bos_idx, pad_idx):
            continue
        out.append(itos[i])
    return "".join(out)


@torch.no_grad()
def eval_model(model, loader, bos_idx, eos_idx, pad_idx, itos, device):
    model.eval()
    preds, refs = [], []
    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        src_lens = batch["src_lens"].to(device)
        out_ids = model.greedy_decode(src_ids, src_lens, max_len=64).cpu().tolist()

        preds.extend([ids_to_text(x, bos_idx, eos_idx, pad_idx, itos) for x in out_ids])
        refs.extend(batch["tgt_text"])
    return evaluate_predictions(preds, refs), preds, refs


def train_seq2seq(
    model,
    train_loader,
    dev_loader,
    pad_idx,
    bos_idx,
    eos_idx,
    itos,
    device,
    lr=1e-3,
    epochs=40,
    patience=10,
):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_idx)

    best_dev = float("inf")
    best_state = None
    bad = 0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for batch in train_loader:
            src_ids = batch["src_ids"].to(device)
            src_lens = batch["src_lens"].to(device)
            tgt_ids = batch["tgt_ids"].to(device)

            logits = model(src_ids, src_lens, tgt_ids)
            targets = tgt_ids[:, 1:]
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            nt = (targets != pad_idx).sum().item()
            total_loss += loss.item() * nt
            total_tokens += nt

        train_loss = total_loss / max(total_tokens, 1)
        dev_metrics, _, _ = eval_model(model, dev_loader, bos_idx, eos_idx, pad_idx, itos, device)
        dev_cer = dev_metrics["cer_mean"]

        history.append(
            {"epoch": ep, "train_loss": train_loss, "dev_cer": dev_cer, "dev_exact": dev_metrics["exact_match"]}
        )

        if dev_cer < best_dev - 1e-6:
            best_dev = dev_cer
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


# ---------------------------------------------------------------------------
# Beam decoding helpers and CHD
# ---------------------------------------------------------------------------
def topk_beam_predictions(model, pairs_split, encode_fn, itos, pad_idx, bos_idx, eos_idx, device, beam_size=5, topk=5):
    preds_top1 = []
    preds_topk = []
    refs = []
    for src_text, tgt_text in pairs_split:
        ids = torch.tensor([encode_fn(src_text, add_bos_eos=True)], dtype=torch.long, device=device)
        src_len = torch.tensor([ids.size(1)], dtype=torch.long, device=device)
        top_list = model.beam_decode_topk(ids, src_len, itos, beam_size=beam_size, topk=topk)
        preds_top1.append(top_list[0][0] if top_list else "")
        preds_topk.append(top_list)
        refs.append(tgt_text)
    return preds_top1, preds_topk, refs


def chd_select(topk_preds: List[Tuple[str, float]], baseline_pred: str) -> str:
    skeleton = strip_diacritics(baseline_pred)
    for cand, _score in topk_preds:
        if strip_diacritics(cand) == skeleton:
            return cand
    return baseline_pred


def constrained_best(topk_preds: List[Tuple[str, float]], baseline_pred: str) -> str:
    skeleton = strip_diacritics(baseline_pred)
    for cand, _score in topk_preds:
        if strip_diacritics(cand) == skeleton:
            return cand
    return baseline_pred


def constrained_beam_predictions(model, pairs_split, encode_fn, itos, baseline_preds, device, beam_size=5):
    preds = []
    for (src_text, _), base in zip(pairs_split, baseline_preds):
        ids = torch.tensor([encode_fn(src_text, add_bos_eos=True)], dtype=torch.long, device=device)
        src_len = torch.tensor([ids.size(1)], dtype=torch.long, device=device)
        skel = strip_diacritics(base)
        pred = model.beam_decode_constrained(ids, src_len, itos, skel, beam_size=beam_size, max_len=64)
        preds.append(pred)
    return preds


def mcnemar_pvalue(preds_a: Sequence[str], preds_b: Sequence[str], refs: Sequence[str]) -> Tuple[int, int, float]:
    """
    Returns n01, n10, p-value (two-sided binomial exact).
    n01: a wrong, b correct. n10: a correct, b wrong.
    """
    from math import comb

    n01 = n10 = 0
    for pa, pb, r in zip(preds_a, preds_b, refs):
        ca = pa == r
        cb = pb == r
        if ca and not cb:
            n10 += 1
        elif cb and not ca:
            n01 += 1
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 0.0
    for i in range(0, k + 1):
        p += comb(n, i) * (0.5 ** n)
    p = min(1.0, 2 * p)
    return n01, n10, p


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_edit_dist(preds, refs, title, outpath: Path):
    eds = [edit_distance(p, r) for p, r in zip(preds, refs)]
    plt.figure()
    plt.hist(eds, bins=range(0, max(eds) + 2))
    plt.title(title)
    plt.xlabel("Edit distance")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def bar_with_ci(names, y, ylow, yhigh, title, ylabel, outpath: Path):
    x = np.arange(len(names))
    yerr = np.vstack([y - np.array(ylow), np.array(yhigh) - y])
    plt.figure(figsize=(11, 6))
    plt.bar(x, y)
    plt.errorbar(x, y, yerr=yerr, fmt="none", capsize=4)
    plt.xticks(x, names, rotation=20, ha="right")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def ecdf_plot(metrics_cache, names, outpath: Path):
    plt.figure(figsize=(11, 6))
    for n in names:
        eds = np.sort(metrics_cache[n]["_eds"])
        y = np.arange(1, len(eds) + 1) / len(eds)
        plt.plot(eds, y, label=n)
    plt.title("ECDF of edit distances (closer to left/top is better)")
    plt.xlabel("Edit distance")
    plt.ylabel("Cumulative proportion")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# Error categorization (tone subset)
# ---------------------------------------------------------------------------
VOWELS = list("aeiouAEIOU") + ["\u00e0", "\u00e2", "\u00e3", "\u00e4", "\u00e1", "\u00e9"]
DIGRAPHS = ["ng", "ny", "nd", "mb", "nj", "nk", "dz", "ts", "ch", "sh", "kw", "gw"]


def classify_error(pred: str, ref: str) -> str:
    if pred == ref:
        return "Correct"
    if strip_diacritics(pred) == strip_diacritics(ref):
        return "Diacritic-only"

    ops = align_ops(pred, ref)
    subs = sum(1 for o, _, _ in ops if o == "sub")
    ins = sum(1 for o, _, _ in ops if o == "ins")
    dels = sum(1 for o, _, _ in ops if o == "del")
    vowel_subs = sum(1 for o, a, b in ops if o == "sub" and (a in VOWELS or b in VOWELS))

    pr = pred.lower()
    rr = ref.lower()
    digraph_flag = any(d in pr or d in rr for d in DIGRAPHS)

    if ins + dels >= subs and abs(len(pred) - len(ref)) > 0:
        return "Insertion/Deletion"
    if vowel_subs >= max(1, subs // 2):
        return "Vowel substitution"
    if digraph_flag:
        return "Digraph/cluster"
    return "Other substitution"


def category_distribution(preds, refs):
    from collections import Counter

    cats = [classify_error(p, r) for p, r in zip(preds, refs)]
    ctr = Counter(cats)
    total = sum(ctr.values())
    df = pd.DataFrame(
        {"category": list(ctr.keys()), "count": list(ctr.values()), "proportion": [ctr[k] / total for k in ctr.keys()]}
    )
    return df.sort_values("count", ascending=False).reset_index(drop=True)


def per_mark_accuracy(preds: Sequence[str], refs: Sequence[str]):
    """Return dict mark -> (correct, total) over combining marks in references."""
    stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for pred, ref in zip(preds, refs):
        ref_bm = base_and_marks(ref)
        pred_bm = base_and_marks(pred)
        if len(ref_bm) != len(pred_bm):
            # count all ref marks as incorrect
            for _, marks in ref_bm:
                for m in marks:
                    stats[m]["total"] += 1
            continue
        for (_, r_marks), (_, p_marks) in zip(ref_bm, pred_bm):
            for m in r_marks:
                stats[m]["total"] += 1
                if m in p_marks:
                    stats[m]["correct"] += 1
    rows = []
    for m, d in stats.items():
        rows.append({"mark": m, "total": d["total"], "correct": d["correct"], "accuracy": d["correct"] / d["total"] if d["total"] else 0.0})
    df = pd.DataFrame(rows)
    return df.sort_values("total", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Optional ByT5 baseline
# ---------------------------------------------------------------------------
def train_eval_byt5(train_pairs, dev_pairs, test_pairs, device, model_name="google/byt5-small", epochs=5, lr=5e-4, batch_size=8):
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    except ImportError:
        print("transformers not installed; skipping ByT5 baseline.", file=sys.stderr)
        return None, None, None

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    def make_dataset(pairs):
        return [{"src": s, "tgt": t} for s, t in pairs]

    train_ds = make_dataset(train_pairs)
    dev_ds = make_dataset(dev_pairs)
    test_ds = make_dataset(test_pairs)

    pad_id = tokenizer.pad_token_id

    def collate(batch):
        src_texts = [b["src"] for b in batch]
        tgt_texts = [b["tgt"] for b in batch]
        enc = tokenizer(src_texts, padding=True, return_tensors="pt")
        with tokenizer.as_target_tokenizer():
            dec = tokenizer(tgt_texts, padding=True, return_tensors="pt")
        labels = dec["input_ids"]
        labels[labels == pad_id] = -100
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        nsteps = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            nsteps += 1
        # quick dev check
        model.eval()
        with torch.no_grad():
            dev_loss = 0.0
            dsteps = 0
            for batch in dev_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                dev_loss += out.loss.item()
                dsteps += 1
        model.train()
        print(f"[ByT5] epoch {ep+1}/{epochs} train_loss={total_loss/max(1,nsteps):.4f} dev_loss={dev_loss/max(1,dsteps):.4f}")

    # Eval
    model.eval()
    preds, refs = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            gen = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=128)
            preds.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
            refs.extend(batch["labels"])
        # decode refs
        refs_text = []
        for b in test_loader:
            labels = b["labels"]
            labels = torch.where(labels == -100, torch.full_like(labels, pad_id), labels)
            refs_text.extend(tokenizer.batch_decode(labels, skip_special_tokens=True))
    # ensure same length
    preds = preds[: len(refs_text)]
    return preds, refs_text, model_name


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main(args):
    csv_path = Path(args.csv).expanduser()
    out_dir = ensure_outdir(Path(args.out_dir))

    pairs = load_pairs(csv_path)
    csv_hash = sha256_file(csv_path)

    # deterministic split with index tracking for reproducibility
    indices = list(range(len(pairs)))
    rng = random.Random(SEED)
    rng.shuffle(indices)
    n = len(indices)
    n_train = int(0.8 * n)
    n_dev = int(0.1 * n)
    train_idx = indices[:n_train]
    dev_idx = indices[n_train : n_train + n_dev]
    test_idx = indices[n_train + n_dev :]

    train_pairs = [pairs[i] for i in train_idx]
    dev_pairs = [pairs[i] for i in dev_idx]
    test_pairs = [pairs[i] for i in test_idx]

    split_manifest = {
        "seed": SEED,
        "train_indices": train_idx,
        "dev_indices": dev_idx,
        "test_indices": test_idx,
    }

    rules = learn_rewrite_rules(train_pairs, max_ngram=3, max_rules=300)
    preds_id, refs_test = predict_identity(test_pairs)
    preds_rb, _ = predict_rules(test_pairs, rules)
    char_map = learn_char_map(train_pairs, min_support=2)
    preds_cm, _ = predict_char_map(test_pairs, char_map)

    stoi, itos = build_char_vocab(pairs)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, dev_loader, test_loader, PAD, BOS, EOS, encode_fn = build_loaders(
        train_pairs, dev_pairs, test_pairs, stoi, batch=args.batch_size
    )

    preds_nn = []
    refs_nn = []
    hist = pd.DataFrame()
    if not args.skip_neural:
        model_nn = Seq2SeqGRU(
            vocab_size=len(itos),
            pad_idx=PAD,
            bos_idx=BOS,
            eos_idx=EOS,
            emb=args.emb,
            hid=args.hid,
            attn_dim=args.attn_dim,
        )
        model_nn, hist = train_seq2seq(
            model_nn,
            train_loader,
            dev_loader,
            pad_idx=PAD,
            bos_idx=BOS,
            eos_idx=EOS,
            itos=itos,
            device=device,
            lr=args.lr,
            epochs=args.epochs,
            patience=args.patience,
        )
        hist.to_csv(out_dir / "neural_training_history.csv", index=False)
        test_metrics_nn, preds_nn, refs_nn = eval_model(model_nn, test_loader, BOS, EOS, PAD, itos, device)
    else:
        test_metrics_nn = {}

    preds_nn_beam_top1 = []
    preds_nn_chd_topk = []
    preds_nn_constrained = []
    preds_byt5 = []
    preds_nn_constrained_beam = []
    if preds_nn:
        preds_top1, preds_topk, _ = topk_beam_predictions(
            model_nn,
            test_pairs,
            encode_fn,
            itos,
            PAD,
            BOS,
            EOS,
            device,
            beam_size=args.beam_size,
            topk=args.topk,
        )
        preds_nn_beam_top1 = preds_top1
        preds_nn_chd_topk = [chd_select(tk, base) for tk, base in zip(preds_topk, preds_cm)]
        preds_nn_constrained = [constrained_best(tk, base) for tk, base in zip(preds_topk, preds_cm)]
        preds_nn_constrained_beam = constrained_beam_predictions(
            model_nn,
            test_pairs,
            encode_fn,
            itos,
            preds_cm,
            device=device,
            beam_size=args.beam_size,
        )

    # Optional ByT5 baseline
    if args.enable_byt5:
        byt5_result = train_eval_byt5(
            train_pairs,
            dev_pairs,
            test_pairs,
            device=device,
            model_name=args.byt5_model,
            epochs=args.byt5_epochs,
            lr=args.byt5_lr,
            batch_size=args.byt5_batch,
        )
        if byt5_result[0] is not None:
            preds_byt5, refs_byt5, byt5_name = byt5_result

    preds_by_model = {
        "Identity (copy)": preds_id,
        "Rule-based (global replace)": preds_rb,
        "Rule-based (char-map)": preds_cm,
    }
    if preds_nn:
        preds_by_model["Neural Seq2Seq (greedy)"] = preds_nn
        preds_by_model["Neural Seq2Seq (beam top1)"] = preds_nn_beam_top1
        preds_by_model["Neural + CHD (top-k fallback)"] = preds_nn_chd_topk
        preds_by_model["Neural constrained (skeleton match)"] = preds_nn_constrained
        preds_by_model["Neural constrained (beam FST)"] = preds_nn_constrained_beam
        refs_for_registry = refs_nn
    else:
        refs_for_registry = refs_test

    # If ByT5 available, align refs and add
    if preds_byt5:
        preds_by_model[f"{args.byt5_model} (fine-tuned)"] = preds_byt5
        # assume test order matches test_pairs; ensure refs
        refs_for_registry = refs_test

    assert all(len(p) == len(refs_for_registry) for p in preds_by_model.values())

    # Per-mark accuracy overall for each model (saved individually)
    def sanitize(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9_\\-]+", "_", name)

    for name, preds in preds_by_model.items():
        df_mark = per_mark_accuracy(preds, refs_for_registry)
        df_mark.to_csv(out_dir / f"per_mark_accuracy_{sanitize(name)}.csv", index=False)

    metrics_cache = {}
    rows = []
    for name, preds in preds_by_model.items():
        m = evaluate_predictions(preds, refs_for_registry)
        ci = bootstrap_ci(preds, refs_for_registry, n_boot=args.n_boot, seed=SEED)
        metrics_cache[name] = m
        rows.append(
            {
                "Model": name,
                "Exact match": m["exact_match"],
                "Exact match 95% CI": f"[{ci['exact_match_ci95_low']:.3f}, {ci['exact_match_ci95_high']:.3f}]",
                "CER (mean)": m["cer_mean"],
                "CER 95% CI": f"[{ci['cer_ci95_low']:.3f}, {ci['cer_ci95_high']:.3f}]",
                "DER (mean)": m["der_mean"],
                "Tone acc": m["tone_acc"],
                "Edit dist (mean)": m["edit_dist_mean"],
                "ED<=1": m["pct_ed_le_1"],
                "ED<=2": m["pct_ed_le_2"],
                "N": len(refs_for_registry),
            }
        )

    names = list(preds_by_model.keys())
    summary_df = pd.DataFrame(rows).sort_values("CER (mean)").reset_index(drop=True)
    summary_df.to_csv(out_dir / "summary_metrics.csv", index=False)

    # McNemar tests vs char-map baseline (if present)
    if "Rule-based (char-map)" in preds_by_model:
        mcn_rows = []
        anchor = "Rule-based (char-map)"
        for name in names:
            if name == anchor:
                continue
            n01, n10, p = mcnemar_pvalue(preds_by_model[anchor], preds_by_model[name], refs_for_registry)
            mcn_rows.append({"Model A": anchor, "Model B": name, "n01 (A wrong, B correct)": n01, "n10 (A correct, B wrong)": n10, "p_value": p})
        if mcn_rows:
            pd.DataFrame(mcn_rows).to_csv(out_dir / "mcnemar_vs_char_map.csv", index=False)

    plot_edit_dist(preds_id, refs_test, "Identity: Edit distance distribution", out_dir / "hist_identity.png")
    plot_edit_dist(preds_rb, refs_test, "Rule-based: Edit distance distribution", out_dir / "hist_rule_based.png")
    if preds_nn:
        plot_edit_dist(preds_nn, refs_nn, "Neural Seq2Seq: Edit distance distribution", out_dir / "hist_neural.png")

    exact = np.array([metrics_cache[n]["exact_match"] for n in names])
    cer_m = np.array([metrics_cache[n]["cer_mean"] for n in names])
    der_m = np.array([metrics_cache[n]["der_mean"] for n in names])
    pct1 = np.array([metrics_cache[n]["pct_ed_le_1"] for n in names])
    pct2 = np.array([metrics_cache[n]["pct_ed_le_2"] for n in names])

    exact_low, exact_high, cer_low, cer_high = [], [], [], []
    for n in names:
        ci = bootstrap_ci(preds_by_model[n], refs_for_registry, n_boot=args.n_boot, seed=SEED)
        exact_low.append(ci["exact_match_ci95_low"])
        exact_high.append(ci["exact_match_ci95_high"])
        cer_low.append(ci["cer_ci95_low"])
        cer_high.append(ci["cer_ci95_high"])

    bar_with_ci(
        names,
        exact,
        exact_low,
        exact_high,
        title="Exact-match accuracy (Test) with 95% bootstrap CI",
        ylabel="Exact match",
        outpath=out_dir / "exact_match_ci.png",
    )
    bar_with_ci(
        names,
        cer_m,
        cer_low,
        cer_high,
        title="Character Error Rate (Test) with 95% bootstrap CI",
        ylabel="CER",
        outpath=out_dir / "cer_ci.png",
    )
    bar_with_ci(
        names,
        der_m,
        der_m,
        der_m,
        title="Diacritic Error Rate (DER) (Test)",
        ylabel="DER",
        outpath=out_dir / "der_bar.png",
    )

    plt.figure(figsize=(11, 6))
    plt.bar(np.arange(len(names)), pct1)
    plt.xticks(np.arange(len(names)), names, rotation=20, ha="right")
    plt.title("Near-miss rate: proportion of test words within 1 edit (ED <= 1)")
    plt.ylabel("Proportion")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "near_miss_ed1.png", dpi=200)
    plt.close()

    plt.figure(figsize=(11, 6))
    plt.bar(np.arange(len(names)), pct2)
    plt.xticks(np.arange(len(names)), names, rotation=20, ha="right")
    plt.title("Near-miss rate: proportion of test words within 2 edits (ED <= 2)")
    plt.ylabel("Proportion")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "near_miss_ed2.png", dpi=200)
    plt.close()

    ecdf_plot(metrics_cache, names, out_dir / "edit_distance_ecdf.png")

    tone_idxs = [i for i, (src, tgt) in enumerate(test_pairs) if tone_accuracy(src, tgt) < 1.0 or tone_accuracy(tgt, tgt) < 1.0]
    tone_refs = [refs_for_registry[i] for i in tone_idxs]

    tone_rows = []
    tone_cache = {}
    for name, preds in preds_by_model.items():
        tone_preds = [preds[i] for i in tone_idxs]
        m = evaluate_predictions(tone_preds, tone_refs)
        ci = bootstrap_ci(tone_preds, tone_refs, n_boot=args.n_boot, seed=SEED)
        tone_cache[name] = m
        tone_rows.append(
            {
                "Model": name,
                "Exact match": m["exact_match"],
                "Exact match 95% CI": f"[{ci['exact_match_ci95_low']:.3f}, {ci['exact_match_ci95_high']:.3f}]",
                "CER (mean)": m["cer_mean"],
                "CER 95% CI": f"[{ci['cer_ci95_low']:.3f}, {ci['cer_ci95_high']:.3f}]",
                "DER (mean)": m["der_mean"],
                "Tone acc": m["tone_acc"],
                "Edit dist (mean)": m["edit_dist_mean"],
                "ED<=1": m["pct_ed_le_1"],
                "ED<=2": m["pct_ed_le_2"],
                "N": len(tone_refs),
            }
        )

    tone_df = pd.DataFrame(tone_rows).sort_values("CER (mean)").reset_index(drop=True)
    tone_df.to_csv(out_dir / "tone_subset_metrics.csv", index=False)

    tone_exact = np.array([tone_cache[n]["exact_match"] for n in names])
    tone_cer_m = np.array([tone_cache[n]["cer_mean"] for n in names])

    tone_exact_low, tone_exact_high, tone_cer_low, tone_cer_high = [], [], [], []
    for n in names:
        tpreds = [preds_by_model[n][i] for i in tone_idxs]
        ci = bootstrap_ci(tpreds, tone_refs, n_boot=args.n_boot, seed=SEED)
        tone_exact_low.append(ci["exact_match_ci95_low"])
        tone_exact_high.append(ci["exact_match_ci95_high"])
        tone_cer_low.append(ci["cer_ci95_low"])
        tone_cer_high.append(ci["cer_ci95_high"])

    bar_with_ci(
        names,
        tone_exact,
        tone_exact_low,
        tone_exact_high,
        title="Tone-only subset: Exact-match accuracy with 95% bootstrap CI",
        ylabel="Exact match",
        outpath=out_dir / "tone_exact_match_ci.png",
    )
    bar_with_ci(
        names,
        tone_cer_m,
        tone_cer_low,
        tone_cer_high,
        title="Tone-only subset: CER with 95% bootstrap CI",
        ylabel="CER",
        outpath=out_dir / "tone_cer_ci.png",
    )

    if preds_nn:
        tone_pred_nn = [preds_nn[i] for i in tone_idxs]
        tone_pred_cm = [preds_cm[i] for i in tone_idxs]
        tone_pred_chd = [preds_nn_chd_topk[i] for i in tone_idxs]
        tone_pred_constrained = [preds_nn_constrained[i] for i in tone_idxs]

        dist_nn = category_distribution(tone_pred_nn, tone_refs)
        dist_cm = category_distribution(tone_pred_cm, tone_refs)
        dist_nn.to_csv(out_dir / "tone_error_categories_neural.csv", index=False)
        dist_cm.to_csv(out_dir / "tone_error_categories_char_map.csv", index=False)

        all_cats = sorted(set(dist_nn["category"]).union(set(dist_cm["category"])))
        nn_props = [
            float(dist_nn.loc[dist_nn["category"] == c, "proportion"].values[0]) if c in set(dist_nn["category"]) else 0.0
            for c in all_cats
        ]
        cm_props = [
            float(dist_cm.loc[dist_cm["category"] == c, "proportion"].values[0]) if c in set(dist_cm["category"]) else 0.0
            for c in all_cats
        ]

        x = np.arange(len(all_cats))
        w = 0.35
        plt.figure(figsize=(11, 6))
        plt.bar(x - w / 2, cm_props, width=w, label="Char-map")
        plt.bar(x + w / 2, nn_props, width=w, label="Neural")
        plt.xticks(x, all_cats, rotation=20, ha="right")
        plt.title("Tone subset: error category proportions (Char-map vs Neural)")
        plt.ylabel("Proportion")
        plt.grid(True, axis="y", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "tone_error_categories.png", dpi=200)
        plt.close()

        # Mark-level accuracies on tone subset
        per_mark_nn = per_mark_accuracy(tone_pred_nn, tone_refs)
        per_mark_cm = per_mark_accuracy(tone_pred_cm, tone_refs)
        per_mark_nn.to_csv(out_dir / "tone_per_mark_accuracy_neural.csv", index=False)
        per_mark_cm.to_csv(out_dir / "tone_per_mark_accuracy_char_map.csv", index=False)

        # Worst cases (top 15 by edit distance) for key models
        def worst_examples(preds, refs, topk=15):
            rows = []
            for p, r in zip(preds, refs):
                rows.append({"ref": r, "pred": p, "ed": edit_distance(p, r), "cer": cer(p, r)})
            rows.sort(key=lambda x: x["ed"], reverse=True)
            return pd.DataFrame(rows[:topk])

        worst_char_map = worst_examples(tone_pred_cm, tone_refs, topk=15)
        worst_neural = worst_examples(tone_pred_nn, tone_refs, topk=15)
        worst_chd = worst_examples(tone_pred_chd, tone_refs, topk=15)
        worst_constrained = worst_examples(tone_pred_constrained, tone_refs, topk=15)
        worst_char_map.to_csv(out_dir / "tone_worst_char_map.csv", index=False)
        worst_neural.to_csv(out_dir / "tone_worst_neural.csv", index=False)
        worst_chd.to_csv(out_dir / "tone_worst_chd.csv", index=False)
        worst_constrained.to_csv(out_dir / "tone_worst_constrained.csv", index=False)

        # CHD help/hurt analysis on tone subset
        help_rows = []
        hurt_rows = []
        tone_srcs_local = [test_pairs[i][0] for i in tone_idxs]
        for nn_pred, chd_pred, ref, src in zip(
            [preds_nn[j] for j in tone_idxs], [preds_nn_chd_topk[j] for j in tone_idxs], tone_refs, tone_srcs_local
        ):
            if nn_pred != ref and chd_pred == ref:
                help_rows.append({"source": src, "ref": ref, "nn": nn_pred, "chd": chd_pred})
            if nn_pred == ref and chd_pred != ref:
                hurt_rows.append({"source": src, "ref": ref, "nn": nn_pred, "chd": chd_pred})
        pd.DataFrame(help_rows).to_csv(out_dir / "tone_chd_help.csv", index=False)
        pd.DataFrame(hurt_rows).to_csv(out_dir / "tone_chd_hurt.csv", index=False)

    # Run manifest for reproducibility
    run_manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "command": " ".join(sys.argv),
        "csv_path": str(csv_path),
        "csv_sha256": csv_hash,
        "git_hash": maybe_git_hash(),
        "seed": SEED,
        "split_indices": split_manifest,
        "args": vars(args),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    print(f"Saved figures and tables to: {out_dir}")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Generate transliteration analysis figures and tables.")
    parser.add_argument(
        "--csv",
        type=str,
        default="Code/Tranliterator/Pichon-to-essono data.csv",
        help="Path to the Pichon->Essono CSV file.",
    )
    parser.add_argument("--out-dir", type=str, default="Code/Tranliterator/outputs", help="Folder to save outputs.")
    parser.add_argument("--device", type=str, default=None, help="Force device, e.g., 'cpu' or 'cuda'.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for neural model.")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs for neural model.")
    parser.add_argument("--patience", type=int, default=10, help="Early-stopping patience.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for neural model.")
    parser.add_argument("--emb", type=int, default=128, help="Embedding dim for neural model.")
    parser.add_argument("--hid", type=int, default=256, help="Hidden size for neural model.")
    parser.add_argument("--attn-dim", type=int, default=128, help="Attention dimension for neural model.")
    parser.add_argument("--skip-neural", action="store_true", help="Skip neural model training/evaluation.")
    parser.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples for CI.")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam width for decoding.")
    parser.add_argument("--topk", type=int, default=5, help="Top-k candidates to keep from beam search.")
    parser.add_argument("--enable-byt5", action="store_true", help="Enable ByT5-small baseline (requires transformers).")
    parser.add_argument("--byt5-model", type=str, default="google/byt5-small", help="ByT5 model name.")
    parser.add_argument("--byt5-epochs", type=int, default=3, help="Fine-tune epochs for ByT5 baseline.")
    parser.add_argument("--byt5-lr", type=float, default=5e-4, help="Learning rate for ByT5 baseline.")
    parser.add_argument("--byt5-batch", type=int, default=8, help="Batch size for ByT5 baseline.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(main(args))
