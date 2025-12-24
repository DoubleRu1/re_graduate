import argparse
import json
import os
import numpy as np
import sys
from pathlib import Path

# Ensure repo root on path for `src` imports when run as a script
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertTokenizerFast
from tqdm import tqdm

from src.data import JsonlREDataset, DataCollator
from src.model import EntityPairMoEForRE
from src.utils import SPECIAL_TOKENS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, default="allenai/scibert_scivocab_uncased")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--test_file", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--local_tokenizer_vocab", type=str, default=None)
    p.add_argument("--use_directional_router", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "router_traces.jsonl")

    if args.local_tokenizer_vocab and os.path.exists(args.local_tokenizer_vocab):
        tokenizer = BertTokenizerFast(vocab_file=args.local_tokenizer_vocab, do_lower_case=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    label2id = ckpt.get("label2id")
    cfg = ckpt.get("config", {})
    id2label = {v: k for k, v in label2id.items()}

    ds = JsonlREDataset(args.test_file, tokenizer=tokenizer, label2id=label2id, max_length=args.max_length)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=DataCollator(tokenizer))

    use_dir = cfg.get("use_directional_router", args.use_directional_router)
    model = EntityPairMoEForRE(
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
        use_directional_router=use_dir,
        use_pair_in_classifier=cfg.get("use_pair_in_classifier", True),
        random_init_encoder=True if args.model_name_or_path == "unused" or cfg.get("random_init_encoder", False) else False,
    )
    model.encoder.resize_token_embeddings(len(tokenizer))
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    with open(out_path, "w", encoding="utf-8") as fout:
        with torch.no_grad():
            for batch in tqdm(dl, desc="Trace"):
                for k in ["input_ids", "attention_mask", "labels", "e1_spans", "e2_spans"]:
                    batch[k] = batch[k].to(device)
                out = model(
                    **{k: batch[k] for k in ["input_ids", "attention_mask", "e1_spans", "e2_spans", "labels"]},
                    direction_flag=(torch.ones(batch["labels"].size(0), device=device) if use_dir else None),
                    return_trace=True,
                )
                logits = out["logits"]
                preds = logits.argmax(dim=-1).cpu().numpy().tolist()
                probs = torch.softmax(logits, dim=-1).cpu().numpy().tolist()
                g_pair = out.get("trace", {}).get("g_pair")
                token_usage = out.get("trace", {}).get("token_usage")
                if g_pair is not None:
                    g_pair = g_pair.cpu().numpy()
                if token_usage is not None:
                    token_usage = token_usage.cpu().numpy()
                for i in range(len(preds)):
                    row = {
                        "text": batch["texts"][i],
                        "gold": id2label[int(batch["labels"][i].cpu().item())],
                        "pred": id2label[preds[i]],
                        "logits": probs[i],
                    }
                    if g_pair is not None:
                        topm = np.argsort(g_pair[i])[::-1]
                        row["pair_top_m_experts"] = topm[: min(8, len(topm))].tolist()
                        row["pair_top_m_probs"] = g_pair[i][topm[: min(8, len(topm))]].tolist()
                    if token_usage is not None:
                        row["token_expert_share"] = token_usage.tolist()
                        row["active_experts"] = int((token_usage > 1e-6).sum())
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    import numpy as np
    main()
