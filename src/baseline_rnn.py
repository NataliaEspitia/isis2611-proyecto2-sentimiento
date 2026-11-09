"""E0 — Línea base profunda entrenada desde cero: Embedding + BiGRU (PyTorch).

Representación: palabras en minúscula y sin tildes (≈31 % de las reseñas viene sin
tildes), más los signos de puntuación como tokens propios porque marcan los
límites de cláusula ("..., pero ..."). Vocabulario construido SOLO con el split
de entrenamiento (palabras con frecuencia >= 2); el resto se mapea a <unk>.

Arquitectura:
    Embedding(V, 200) -> Dropout -> BiGRU(128 por dirección) ->
    [max-pooling ; mean-pooling ; último estado oculto de cada dirección] ->
    Dropout -> Linear(3)

La BiGRU lee la reseña en ambos sentidos, de modo que la representación de cada
palabra depende de su contexto (negaciones, conectores). Se usan secuencias
empaquetadas (pack_padded_sequence) para que el padding no contamine los estados.
"""
import collections
import math
import re
import time
import unicodedata
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .common import LABEL2ID, LABELS, get_device, set_seed

_TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+|[.,;:!?¿¡()]", re.UNICODE)


def normalize(text):
    text = unicodedata.normalize('NFKD', str(text).lower())
    return ''.join(c for c in text if not unicodedata.combining(c))


def tokenize_words(text):
    return _TOKEN.findall(normalize(text))


class Vocab:
    PAD, UNK = 0, 1

    def __init__(self, texts, min_freq=2, max_size=50000):
        counter = collections.Counter(tok for t in texts for tok in tokenize_words(t))
        words = [w for w, c in counter.most_common(max_size) if c >= min_freq]
        self.itos = ['<pad>', '<unk>'] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_len=200):
        ids = [self.stoi.get(tok, self.UNK) for tok in tokenize_words(text)][:max_len]
        return ids or [self.UNK]


@dataclass
class RNNConfig:
    emb_dim: int = 200
    hidden: int = 128
    dropout: float = 0.3
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 15
    patience: int = 3
    max_len: int = 200
    min_freq: int = 2
    seed: int = 42

    def to_dict(self):
        return asdict(self)


class BiGRUClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=200, hidden=128, dropout=0.3, n_classes=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden * 2 * 3, n_classes)

    def forward(self, ids, lengths):
        x = self.emb_dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        mask = (ids != 0).unsqueeze(-1)
        max_pool = out.masked_fill(~mask, -1e4).max(dim=1).values
        mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        last = torch.cat([h[0], h[1]], dim=-1)          # estado final adelante + atrás
        return self.out(self.dropout(torch.cat([max_pool, mean_pool, last], dim=-1)))


def _batches(encoded, labels, batch_size, shuffle, generator=None):
    idx = torch.randperm(len(encoded), generator=generator).tolist() if shuffle else list(range(len(encoded)))
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        lens = torch.tensor([len(encoded[i]) for i in b])
        ids = torch.zeros((len(b), int(lens.max())), dtype=torch.long)
        for j, i in enumerate(b):
            ids[j, :lens[j]] = torch.tensor(encoded[i])
        y = torch.tensor(labels[b]) if labels is not None else None
        yield b, ids, lens, y


@torch.no_grad()
def predict_proba_rnn(model, vocab, texts, max_len=200, batch_size=256):
    device = next(model.parameters()).device
    model.eval()
    enc = [vocab.encode(t, max_len) for t in texts]
    probs = np.zeros((len(enc), len(LABELS)), dtype=np.float32)
    for b, ids, lens, _ in _batches(enc, None, batch_size, shuffle=False):
        probs[b] = torch.softmax(model(ids.to(device), lens), -1).cpu().numpy()
    return probs


def train_rnn(train_texts, train_labels, cfg: RNNConfig, val_texts=None, val_labels=None, log=print):
    set_seed(cfg.seed)
    device = get_device()
    vocab = Vocab(train_texts, min_freq=cfg.min_freq)
    model = BiGRUClassifier(len(vocab), cfg.emb_dim, cfg.hidden, cfg.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    enc = [vocab.encode(t, cfg.max_len) for t in train_texts]
    y = np.array([LABEL2ID[label] for label in train_labels])
    y_val = np.array([LABEL2ID[label] for label in val_labels]) if val_texts is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * math.ceil(len(enc) / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(cfg.seed)
    log(f"[E0] vocab={len(vocab)} params={n_params/1e6:.2f}M n_train={len(enc)} device={device}")

    history, best, best_state, best_probs, bad, t0 = [], -1, None, None, 0, time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot_loss, tot_ok, tot_n = 0.0, 0, 0
        for b, ids, lens, yb in _batches(enc, y, cfg.batch_size, True, gen):
            ids, yb = ids.to(device), yb.to(device)
            logits = model(ids, lens)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(b)
            tot_ok += (logits.argmax(-1) == yb).sum().item()
            tot_n += len(b)
        row = {'epoch': epoch, 'train_loss': tot_loss / tot_n, 'train_acc': tot_ok / tot_n, 'minutes': (time.time() - t0) / 60}
        if val_texts is not None:
            probs = predict_proba_rnn(model, vocab, val_texts, cfg.max_len)
            row['val_loss'] = float(-np.mean(np.log(probs[np.arange(len(y_val)), y_val] + 1e-12)))
            row['val_acc'] = float((probs.argmax(1) == y_val).mean())
            if row['val_acc'] > best:
                best, best_probs, bad = row['val_acc'], probs, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        history.append(row)
        log(f"[E0 época {epoch}] " + ' '.join(f"{k}={v:.4f}" for k, v in row.items() if k != 'epoch'))
        if val_texts is not None and bad >= cfg.patience:
            log('[E0] early stopping')
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    best_epoch = int(hist.loc[hist['val_acc'].idxmax(), 'epoch']) if 'val_acc' in hist else cfg.epochs
    return {'model': model, 'vocab': vocab, 'history': hist, 'best_epoch': best_epoch, 'val_probs': best_probs,
            'info': {'total_params': n_params, 'trainable_params': n_params, 'vocab_size': len(vocab),
                     'n_train': len(enc), 'train_minutes': (time.time() - t0) / 60}}
