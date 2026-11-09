"""Fine-tuning de encoders multilingües preentrenados (XLM-RoBERTa, mDeBERTa-v3).

Se implementa un loop de entrenamiento explícito en PyTorch (en lugar de
`transformers.Trainer`) para que cada decisión sea visible y defendible:

* Representación: tokenización subword (SentencePiece) del modelo base; padding
  dinámico por batch y agrupación por longitud para no desperdiciar cómputo.
* Arquitectura: encoder Transformer preentrenado + cabeza de clasificación
  (dense + tanh + dropout + proyección a 3 clases) sobre el token <s>/[CLS].
* Pérdida: entropía cruzada multiclase (opcionalmente con label smoothing).
* Optimización: AdamW con weight decay desacoplado, warmup lineal y decaimiento
  lineal del learning rate, recorte de gradiente (norma 1.0) y precisión mixta
  bf16. Opcional: learning rate decreciente por capa (LLRD) y congelar la matriz
  de embeddings.
* Selección: se evalúa en validación al final de cada época y se conservan los
  pesos de la mejor época (early stopping).
"""
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import LABEL2ID, LABELS, get_device, set_seed


@dataclass
class TransformerConfig:
    model_name: str = "FacebookAI/xlm-roberta-base"
    max_length: int = 256
    lr: float = 2e-5
    head_lr: float | None = None        # lr de la cabeza; None = mismo lr
    weight_decay: float = 0.01
    epochs: int = 4
    batch_size: int = 16
    grad_accum: int = 1
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.0
    llrd: float = 1.0                   # factor de decaimiento del lr por capa (1.0 = sin LLRD)
    freeze_embeddings: bool = False
    gradient_checkpointing: bool = False
    bf16: bool = True
    eval_batch_size: int = 64
    patience: int | None = None         # early stopping (épocas sin mejorar); None = desactivado
    seed: int = 42
    log_every: int = 100

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------
# Datos: tokenización, batches agrupados por longitud y padding dinámico
# --------------------------------------------------------------------------------------
def tokenize(tokenizer, texts, max_length):
    enc = tokenizer(list(texts), truncation=True, max_length=max_length, add_special_tokens=True)
    return enc["input_ids"]


def token_lengths(tokenizer, texts):
    enc = tokenizer(list(texts), truncation=False, add_special_tokens=True)
    return np.array([len(x) for x in enc["input_ids"]])


def length_bucketed_batches(lengths, batch_size, generator, bucket_mult=50):
    """Mezcla aleatoria, ordena por longitud dentro de bloques grandes y vuelve a mezclar los batches.

    Así cada batch tiene textos de longitud parecida (menos padding) pero el orden
    de los batches sigue siendo aleatorio en cada época.
    """
    idx = torch.randperm(len(lengths), generator=generator).tolist()
    chunk = batch_size * bucket_mult
    batches = []
    for start in range(0, len(idx), chunk):
        part = sorted(idx[start:start + chunk], key=lambda i: lengths[i])
        batches.extend(part[j:j + batch_size] for j in range(0, len(part), batch_size))
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[k] for k in order]


def collate(ids_list, pad_id, device):
    max_len = max(len(x) for x in ids_list)
    input_ids = torch.full((len(ids_list), max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((len(ids_list), max_len), dtype=torch.long)
    for i, ids in enumerate(ids_list):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention[i, :len(ids)] = 1
    return input_ids.to(device, non_blocking=True), attention.to(device, non_blocking=True)


# --------------------------------------------------------------------------------------
# Modelo y optimizador
# --------------------------------------------------------------------------------------
def load_model_and_tokenizer(cfg: TransformerConfig, device=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or get_device()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID,
    )
    if cfg.freeze_embeddings:
        emb = model.get_input_embeddings()
        emb.weight.requires_grad_(False)
        if cfg.bf16 and device.type == "cuda":
            emb.to(torch.bfloat16)  # matriz congelada: guardarla en bf16 ahorra memoria de GPU
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    return model, tokenizer


def _layer_id(name: str, n_layers: int) -> int:
    """0 = embeddings, 1..L = capas del encoder, L+1 = cabeza de clasificación."""
    m = re.search(r"encoder\.layer\.(\d+)\.", name)
    if m:
        return int(m.group(1)) + 1
    if name.startswith(("classifier", "pooler")) or ".pooler." in name:
        return n_layers + 1
    return 0


def build_optimizer(model, cfg: TransformerConfig):
    n_layers = model.config.num_hidden_layers
    head_lr = cfg.head_lr or cfg.lr
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        layer = _layer_id(name, n_layers)
        if layer == n_layers + 1:
            lr = head_lr
        else:
            lr = cfg.lr * (cfg.llrd ** (n_layers + 1 - layer))
        no_decay = p.ndim == 1 or name.endswith(".bias") or "LayerNorm" in name or "layernorm" in name
        wd = 0.0 if no_decay else cfg.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    param_groups = [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]
    fused = torch.cuda.is_available()
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-6, fused=fused)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------------------
# Inferencia
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict_proba(model, tokenizer, texts, max_length=256, batch_size=64, bf16=True, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    ids = tokenize(tokenizer, texts, max_length)
    order = np.argsort([len(x) for x in ids])
    probs = np.zeros((len(ids), len(LABELS)), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        b = order[start:start + batch_size]
        input_ids, attention = collate([ids[i] for i in b], tokenizer.pad_token_id, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention).logits
        probs[b] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return probs


# --------------------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------------------
def train_transformer(train_texts, train_labels, cfg: TransformerConfig, val_texts=None, val_labels=None,
                      log=print):
    """Entrena con (train_texts, train_labels). Si hay validación, evalúa por época y
    devuelve el modelo con los pesos de la mejor época (accuracy de validación).

    Devuelve dict con: model, tokenizer, history (DataFrame), best_epoch, val_probs, info.
    """
    set_seed(cfg.seed)
    device = get_device()
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer = load_model_and_tokenizer(cfg, device)
    total_params, trainable_params = count_parameters(model)

    y_train = np.array([LABEL2ID[label] for label in train_labels])
    ids_train = tokenize(tokenizer, train_texts, cfg.max_length)
    lengths = [len(x) for x in ids_train]
    n_truncated = int(sum(length >= cfg.max_length for length in lengths))
    has_val = val_texts is not None
    if has_val:
        y_val = np.array([LABEL2ID[label] for label in val_labels])

    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = math.ceil(math.ceil(len(ids_train) / cfg.batch_size) / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    generator = torch.Generator().manual_seed(cfg.seed)
    trainable = [p for p in model.parameters() if p.requires_grad]

    log(f"[train] modelo={cfg.model_name} params={total_params/1e6:.1f}M entrenables={trainable_params/1e6:.1f}M "
        f"n_train={len(ids_train)} truncados={n_truncated} pasos={total_steps} device={device}")

    history, best_acc, best_epoch, best_state, best_val_probs, bad_epochs = [], -1.0, None, None, None, 0
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batches = length_bucketed_batches(lengths, cfg.batch_size, generator)
        run_loss, run_correct, run_n = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, b in enumerate(batches, start=1):
            input_ids, attention = collate([ids_train[i] for i in b], tokenizer.pad_token_id, device)
            y = torch.tensor(y_train[b], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.bf16 and device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention).logits
            loss = loss_fn(logits.float(), y)
            (loss / cfg.grad_accum).backward()
            if step % cfg.grad_accum == 0 or step == len(batches):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            run_loss += loss.item() * len(b)
            run_correct += (logits.argmax(-1) == y).sum().item()
            run_n += len(b)
            if cfg.log_every and step % cfg.log_every == 0:
                log(f"  ep{epoch} paso {step}/{len(batches)} loss={run_loss/run_n:.4f} "
                    f"acc={run_correct/run_n:.4f} lr={scheduler.get_last_lr()[0]:.2e} t={time.time()-t0:.0f}s")
        row = {"epoch": epoch, "train_loss": run_loss / run_n, "train_acc": run_correct / run_n,
               "minutes": (time.time() - t0) / 60}
        if has_val:
            val_probs = predict_proba(model, tokenizer, val_texts, cfg.max_length, cfg.eval_batch_size, cfg.bf16, device)
            row["val_loss"] = float(-np.mean(np.log(val_probs[np.arange(len(y_val)), y_val] + 1e-12)))
            row["val_acc"] = float((val_probs.argmax(1) == y_val).mean())
            if row["val_acc"] > best_acc:
                best_acc, best_epoch, bad_epochs = row["val_acc"], epoch, 0
                best_val_probs = val_probs
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
        history.append(row)
        log(f"[época {epoch}] " + " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch"))
        if has_val and cfg.patience is not None and bad_epochs >= cfg.patience:
            log(f"[early stopping] sin mejora en {cfg.patience} épocas")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"total_params": total_params, "trainable_params": trainable_params, "n_train": len(ids_train),
            "n_truncated": n_truncated, "train_minutes": (time.time() - t0) / 60,
            "max_memory_gb": (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else None}
    return {"model": model, "tokenizer": tokenizer, "history": pd.DataFrame(history), "best_epoch": best_epoch,
            "val_probs": best_val_probs, "info": info}


def save_model(model, tokenizer, out_dir, half=True):
    """Guarda en formato Hugging Face (safetensors + config + tokenizer).

    half=True guarda los pesos en float16 (la mitad del tamaño). Para inferencia
    la diferencia en predicciones es despreciable.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    if half:
        state = {k: (v.detach().to("cpu").half() if v.is_floating_point() else v.detach().cpu()) for k, v in state.items()}
    model.save_pretrained(out_dir, state_dict=state, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    return out_dir


def load_saved_model(model_dir, device=None, dtype=torch.float32):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, torch_dtype=dtype).to(device)
    model.eval()
    return model, tokenizer
