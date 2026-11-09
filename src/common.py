"""Utilidades compartidas: etiquetas, semillas y dispositivo."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # requerido para cuBLAS determinístico
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import random

import numpy as np
import torch

LABELS = ["negativo", "neutral", "positivo"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}


def set_seed(seed: int, deterministic: bool = True):
    """Fija todas las fuentes de aleatoriedad (Python, NumPy, PyTorch CPU/GPU).

    Con deterministic=True se piden algoritmos determinísticos a PyTorch/cuDNN: en la
    misma máquina y versión de librerías, re-ejecutar produce los mismos números.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
