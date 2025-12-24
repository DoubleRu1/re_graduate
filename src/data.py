import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .utils import SPECIAL_TOKENS


E1_START, E1_END, E2_START, E2_END = SPECIAL_TOKENS


def replace_entity_markers(text: str) -> str:
    # Robustly replace markers while keeping inner text intact.
    # Allow extra spaces inside brackets like <<  a  >>
    text = re.sub(r"<<\s*", E1_START + " ", text)
    text = re.sub(r"\s*>>", " " + E1_END, text)
    text = re.sub(r"\[\[\s*", E2_START + " ", text)
    text = re.sub(r"\s*\]\]", " " + E2_END, text)
    return text


def find_span_ids(input_ids: List[int], e1_start_id: int, e1_end_id: int, e2_start_id: int, e2_end_id: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    def find_idx(lst, val):
        try:
            return lst.index(val)
        except ValueError:
            return -1

    s1 = find_idx(input_ids, e1_start_id)
    e1 = find_idx(input_ids, e1_end_id)
    s2 = find_idx(input_ids, e2_start_id)
    e2 = find_idx(input_ids, e2_end_id)
    return (s1 + 1, e1 - 1), (s2 + 1, e2 - 1)


@dataclass
class JsonExample:
    text: str
    label: str


class JsonlREDataset(Dataset):
    def __init__(self, path: str, tokenizer, label2id: Optional[Dict[str, int]] = None, max_length: int = 256, filter_invalid: bool = True):
        self.path = path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.filter_invalid = filter_invalid
        self.rows: List[Dict] = []
        self.errors = {"missing_markers": 0, "empty_span": 0}
        import json
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                text = obj.get("text", "")
                label = obj.get("label", None)
                if label is None:
                    continue
                self.rows.append({"text": text, "label": label})

        # Build label2id if not provided
        if label2id is None:
            labels = sorted(list({r["label"] for r in self.rows}))
            self.label2id = {l: i for i, l in enumerate(labels)}
        else:
            self.label2id = label2id

        # Precompute special token ids
        self.e1_start_id = self.tokenizer.convert_tokens_to_ids(E1_START)
        self.e1_end_id = self.tokenizer.convert_tokens_to_ids(E1_END)
        self.e2_start_id = self.tokenizer.convert_tokens_to_ids(E2_START)
        self.e2_end_id = self.tokenizer.convert_tokens_to_ids(E2_END)

        self.samples: List[Dict] = []
        for r in self.rows:
            raw_text = r["text"]
            text = replace_entity_markers(raw_text)
            if E1_START not in text or E1_END not in text or E2_START not in text or E2_END not in text:
                self.errors["missing_markers"] += 1
                if self.filter_invalid:
                    continue
            enc = self.tokenizer(
                text,
                padding=False,
                truncation=True,
                max_length=self.max_length,
                return_offsets_mapping=False,
            )
            input_ids = enc["input_ids"]
            e1_span, e2_span = find_span_ids(input_ids, self.e1_start_id, self.e1_end_id, self.e2_start_id, self.e2_end_id)
            if e1_span[0] > e1_span[1] or e2_span[0] > e2_span[1]:
                self.errors["empty_span"] += 1
                if self.filter_invalid:
                    continue
            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": enc["attention_mask"],
                "e1_span": e1_span,
                "e2_span": e2_span,
                "label": self.label2id[r["label"]],
                "text": raw_text,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class DataCollator:
    def __init__(self, tokenizer, pad_to_multiple_of: Optional[int] = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: List[Dict]):
        input_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
        attention_masks = [torch.tensor(x["attention_mask"], dtype=torch.long) for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        # pad
        padded = self.tokenizer.pad(
            {"input_ids": input_ids, "attention_mask": attention_masks},
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        # spans need to be adjusted if padding left (we use right padding so safe)
        e1_spans = torch.tensor([x["e1_span"] for x in batch], dtype=torch.long)
        e2_spans = torch.tensor([x["e2_span"] for x in batch], dtype=torch.long)
        return {
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "labels": labels,
            "e1_spans": e1_spans,
            "e2_spans": e2_spans,
            "texts": [x["text"] for x in batch],
        }

