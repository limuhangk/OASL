from dataclasses import dataclass
from pathlib import Path
import os
import random

import numpy as np
import torch


@dataclass
class ModelInfo:
    d: torch.Tensor = None
    p: torch.Tensor = None
    pos: torch.Tensor = None
    matching_weight: torch.Tensor = None
    shapelet_preds: torch.Tensor = None
    preds: torch.Tensor = None
    loss: torch.Tensor = None


@dataclass
class ClassificationResult:
    x_data: torch.Tensor = None
    shapelets: list = None
    trues: torch.Tensor = None
    preds: torch.Tensor = None
    shapelet_preds: torch.Tensor = None
    p: torch.Tensor = None
    d: torch.Tensor = None
    w: torch.Tensor = None
    loss: float = None
    accuracy: float = None


class EarlyStopping:
    def __init__(self, patience=50, verbose=True, delta=0.0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score, model, path):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model, path)
            return

        if score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(model, path)

    @staticmethod
    def save_checkpoint(model, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(path, "checkpoint.pth"))


def convert_to_hms(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def gini_coefficient(w):
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == 1:
        w = w[None, :]
    values = []
    for row in w:
        if row.size == 0 or np.allclose(np.abs(row).sum(), 0):
            values.append(0.0)
            continue
        x = np.sort(np.abs(row))
        n = len(x)
        idx = np.arange(1, n + 1)
        total = x.sum()
        values.append((2 * np.sum(idx * x)) / (n * total) - (n + 1) / n)
    return float(np.mean(values))
