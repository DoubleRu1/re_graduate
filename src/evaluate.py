import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertTokenizerFast
from tqdm import tqdm

from .data import JsonlREDataset, DataCollator
from .metrics import compute_metrics, save_per_class_csv, save_confusion_matrix
from .model import EntityPairMoEForRE
from .utils import SPECIAL_TOKENS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, default="allenai/scibert_scivocab_uncased")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--file", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--local_tokenizer_vocab", type=str, default=None)
    p.add_argument("--use_directional_router", action="store_true")
    p.add_argument("--directional_labels_file", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.local_tokenizer_vocab and os.path.exists(args.local_tokenizer_vocab):
        tokenizer = BertTokenizerFast(vocab_file=args.local_tokenizer_vocab, do_lower_case=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    # Load label maps from checkpoint metadata
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    label2id = ckpt.get("label2id")
    cfg = ckpt.get("config", {})
    id2label = {v: k for k, v in label2id.items()}

    ds = JsonlREDataset(args.file, tokenizer=tokenizer, label2id=label2id, max_length=args.max_length)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=DataCollator(tokenizer))

    # Rebuild model with training-time hyperparameters from checkpoint
    kw = dict(
        model_name_or_path=args.model_name_or_path,
        num_labels=len(label2id),
        disable_moe=cfg.get("disable_moe", False),
        moe_layers=cfg.get("moe_layers", 2),
        num_experts=cfg.get("num_experts", 8),
        top_k=cfg.get("top_k", 2),
        pair_top_m=cfg.get("pair_top_m", 4),
        d_pair=cfg.get("d_pair", None),
        routing_mode=cfg.get("routing_mode", "hard_topm"),
        router_use_token_only=cfg.get("router_use_token_only", False),
        router_temperature=cfg.get("router_temperature", 1.0),
        pair_temperature=cfg.get("pair_temperature", 1.0),
        gate_dropout=cfg.get("gate_dropout", 0.0),
        use_directional_router=cfg.get("use_directional_router", args.use_directional_router),
        use_pair_in_classifier=cfg.get("use_pair_in_classifier", True),
        random_init_encoder=True if args.model_name_or_path == "unused" or cfg.get("random_init_encoder", False) else False,
    )
    model = EntityPairMoEForRE(**kw)
    model.encoder.resize_token_embeddings(len(tokenizer))
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in tqdm(dl, desc="Eval"):
            for k in ["input_ids", "attention_mask", "labels", "e1_spans", "e2_spans"]:
                batch[k] = batch[k].to(device)
            out = model(
                **{k: batch[k] for k in ["input_ids", "attention_mask", "e1_spans", "e2_spans", "labels"]},
                direction_flag=(torch.ones(batch["labels"].size(0), device=device) if kw.get("use_directional_router", False) else None),
            )
            logits = out["logits"]
            preds = logits.argmax(dim=-1).cpu().numpy().tolist()
            y_pred.extend(preds)
            y_true.extend(batch["labels"].cpu().numpy().tolist())

    labels = sorted(list(set(y_true)))
    metrics = compute_metrics(y_true, y_pred, labels, {i: id2label[i] for i in labels})
    if args.directional_labels_file and os.path.exists(args.directional_labels_file):
        with open(args.directional_labels_file, "r", encoding="utf-8") as f:
            dir_labels = json.load(f)
        sens = set(dir_labels.get("sensitive", []))
        sens_ids = [i for i in labels if id2label[i] in sens]
        if len(sens_ids) > 0:
            yy_true = [t for t in y_true if t in sens_ids]
            yy_pred = [p for (p, t) in zip(y_pred, y_true) if t in sens_ids]
            if len(yy_true) > 0:
                sens_metrics = compute_metrics(yy_true, yy_pred, sorted(sens_ids), {i: id2label[i] for i in sens_ids})
                metrics["macro_f1_direction_sensitive"] = sens_metrics["macro_f1"]
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    save_per_class_csv(metrics["per_class"], os.path.join(args.output_dir, "per_class.csv"))
    save_confusion_matrix(y_true, y_pred, labels, {i: id2label[i] for i in labels}, os.path.join(args.output_dir, "confusion_matrix.csv"))
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
