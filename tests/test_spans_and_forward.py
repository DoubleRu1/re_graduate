import os
import torch
from transformers import BertTokenizerFast

from src.data import JsonlREDataset, DataCollator
from src.model import EntityPairMoEForRE


def test_spans_and_forward(tmp_path):
    # Prepare a tiny jsonl file
    data_path = os.path.join(tmp_path, "toy.jsonl")
    with open(data_path, "w", encoding="utf-8") as f:
        f.write('{"text": "<< Epidermal growth factor receptor >> inhibitors include [[ gefitinib ]] and erlotinib.", "label": "INHIBITOR", "metadata": []}\n')

    # Local tiny vocab for tokenizer
    vocab_path = os.path.join(os.path.dirname(__file__), "toy_vocab.txt")
    tok = BertTokenizerFast(vocab_file=vocab_path, do_lower_case=True)
    tok.add_special_tokens({"additional_special_tokens": ["[E1_START]", "[E1_END]", "[E2_START]", "[E2_END]"]})

    ds = JsonlREDataset(data_path, tokenizer=tok, label2id=None, max_length=64)
    assert len(ds) == 1
    sample = ds[0]
    # Ensure spans are valid and in order
    e1_s, e1_e = sample["e1_span"]
    e2_s, e2_e = sample["e2_span"]
    assert 0 <= e1_s <= e1_e < len(sample["input_ids"])  # span non-empty
    assert 0 <= e2_s <= e2_e < len(sample["input_ids"])  # span non-empty

    collator = DataCollator(tok)
    batch = collator([sample])

    model = EntityPairMoEForRE(model_name_or_path="unused", num_labels=len(ds.label2id), disable_moe=False, moe_layers=1, random_init_encoder=True)
    model.encoder.resize_token_embeddings(len(tok))
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        e1_spans=batch["e1_spans"],
        e2_spans=batch["e2_spans"],
        labels=batch["labels"],
    )
    assert "logits" in out and out["logits"].shape[-1] == len(ds.label2id)

