from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
import pandas as pd


def compute_metrics(y_true: List[int], y_pred: List[int], labels: List[int], label_names: Dict[int, str]):
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro", labels=labels)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = []
    for i, lid in enumerate(labels):
        per_class.append({
            "label_id": int(lid),
            "label": label_names.get(int(lid), str(lid)),
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        })
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro),
        "per_class": per_class,
    }


def save_per_class_csv(per_class: List[Dict], path: str):
    df = pd.DataFrame(per_class)
    df.to_csv(path, index=False)


def save_confusion_matrix(y_true: List[int], y_pred: List[int], labels: List[int], label_names: Dict[int, str], path: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    df = pd.DataFrame(cm, index=[label_names[i] for i in labels], columns=[label_names[i] for i in labels])
    df.to_csv(path)

