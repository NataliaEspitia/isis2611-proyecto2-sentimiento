"""Submission auxiliar: EmbeddingBag + MLP.

Reproduce envios/entrega7_embeddingbag.csv. La arquitectura es un control de
capacidad; NO reemplaza el BiGRU ni los transformers del notebook principal.

La época 13 se fijó previamente usando el split de validación. Para crear la
submission se reentrena desde cero con TODO train durante exactamente 13 épocas
y eval.csv solo se usa al final para inferencia.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"[\wÀ-ÖØ-öø-ÿ']+", re.UNICODE)
LABEL2ID = {"negativo": 0, "neutral": 1, "positivo": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_vocab(texts, max_vocab=50000, min_freq=2):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {"<unk>": 0}
    for token, count in counts.most_common(max_vocab - 1):
        if count >= min_freq:
            vocab[token] = len(vocab)
    return vocab


class TrainDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.texts = list(texts)
        self.labels = [LABEL2ID[x] for x in labels]
        self.vocab = vocab

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        ids = [self.vocab.get(w, 0) for w in tokenize(self.texts[i])] or [0]
        return ids, self.labels[i]


class PredictDataset(Dataset):
    def __init__(self, texts, vocab):
        self.texts = list(texts)
        self.vocab = vocab

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return [self.vocab.get(w, 0) for w in tokenize(self.texts[i])] or [0]


def collate_train(batch):
    values, offsets, labels = [], [], []
    cursor = 0
    for ids, y in batch:
        offsets.append(cursor)
        values.extend(ids)
        cursor += len(ids)
        labels.append(y)
    return (
        torch.tensor(values, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def collate_predict(batch):
    values, offsets = [], []
    cursor = 0
    for ids in batch:
        offsets.append(cursor)
        values.extend(ids)
        cursor += len(ids)
    return torch.tensor(values, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class EmbeddingMLP(nn.Module):
    def __init__(self, vocab_size, emb_dim=160):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, emb_dim, mode="mean")
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.ReLU(),
            nn.Dropout(.35),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(.25),
            nn.Linear(64, 3),
        )

    def forward(self, values, offsets):
        return self.classifier(self.embedding(values, offsets))


def main():
    seed_everything(42)
    train = pd.read_csv(ROOT / "train.csv")
    eval_df = pd.read_csv(ROOT / "eval.csv")
    sample = pd.read_csv(ROOT / "sample_submission.csv")

    vocab = build_vocab(train.text)
    loader = DataLoader(
        TrainDataset(train.text, train.label, vocab),
        batch_size=256, shuffle=True, collate_fn=collate_train,
    )

    model = EmbeddingMLP(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, 14):
        model.train()
        total = 0.0
        for values, offsets, y in loader:
            opt.zero_grad()
            logits = model(values, offsets)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        print(f"epoch={epoch:02d} train_loss={total/len(train):.4f}")

    model.eval()
    pred = []
    eval_loader = DataLoader(
        PredictDataset(eval_df.text, vocab),
        batch_size=512, shuffle=False, collate_fn=collate_predict,
    )
    with torch.no_grad():
        for values, offsets in eval_loader:
            pred.extend(model(values, offsets).argmax(1).tolist())

    sub = pd.DataFrame({"id": eval_df.id, "answer": [ID2LABEL[i] for i in pred]})
    sub = sub.set_index("id").loc[sample.id].reset_index()

    assert list(sub.columns) == ["id", "answer"]
    assert len(sub) == len(sample)
    assert (sub.id.values == sample.id.values).all()
    assert sub.answer.isin(LABEL2ID).all()

    out = ROOT / "envios" / "entrega7_embeddingbag.csv"
    out.parent.mkdir(exist_ok=True)
    sub.to_csv(out, index=False)
    print("Guardado:", out)
    print(sub.answer.value_counts(normalize=True).round(4).to_dict())


if __name__ == "__main__":
    main()
