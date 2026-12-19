"""Shared helpers for DLC Assignment 1: same threshold rule and metrics for every model."""
import random
import numpy as np
from sklearn.metrics import (average_precision_score, precision_score, recall_score,
                             f1_score, roc_curve, confusion_matrix)

SEEDS = [42, 1024, 2026]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def pick_threshold(y_val, p_val, max_fpr=0.01):
    """Threshold with the highest Recall on validation under FPR <= max_fpr.
    Among equal-Recall thresholds the highest one (fewest false alarms) is taken."""
    fpr, tpr, thr = roc_curve(y_val, p_val)
    ok = np.where(fpr <= max_fpr)[0]
    best = tpr[ok].max()
    i = ok[np.where(tpr[ok] == best)[0][0]]
    return float(thr[i])

def evaluate(y_true, p, thr):
    """All metrics at a FIXED threshold (prediction = p >= thr). PR-AUC is threshold-free."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y_true, p),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
