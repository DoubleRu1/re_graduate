import json
import os
import random
import time
from dataclasses import asdict
from typing import Any, Dict

import numpy as np
import torch


SPECIAL_TOKENS = ["[E1_START]", "[E1_END]", "[E2_START]", "[E2_END]"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_json(path: str, obj: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_label_maps(output_dir: str, label2id: Dict[str, int]):
    ensure_dir(output_dir)
    id2label = {v: k for k, v in label2id.items()}
    write_json(os.path.join(output_dir, "label2id.json"), label2id)
    write_json(os.path.join(output_dir, "id2label.json"), id2label)


class SimpleLogger:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        ensure_dir(output_dir)
        self.log_path = os.path.join(output_dir, "train.log")
        self.start_ts = time.time()
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("")

    def log(self, msg: str):
        ts = time.time() - self.start_ts
        line = f"[{ts:8.2f}s] {msg}"
        print(line)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def dump_config(output_dir: str, args: Any):
    ensure_dir(output_dir)
    if hasattr(args, "__dict__"):
        cfg = vars(args)
    else:
        try:
            cfg = asdict(args)
        except Exception:
            cfg = dict(args)
    write_json(os.path.join(output_dir, "config.json"), cfg)

