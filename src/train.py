import argparse
import json
import os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertTokenizerFast, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm

from .data import JsonlREDataset, DataCollator
from .model import EntityPairMoEForRE
from .metrics import compute_metrics, save_per_class_csv, save_confusion_matrix
from .utils import set_seed, ensure_dir, save_label_maps, dump_config, SPECIAL_TOKENS


def parse_args():
    p = argparse.ArgumentParser()
    # IO
    p.add_argument("--model_name_or_path", type=str, default="allenai/scibert_scivocab_uncased")
    p.add_argument("--train_file", type=str, required=True)
    p.add_argument("--valid_file", type=str, required=True)
    p.add_argument("--test_file", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--local_tokenizer_vocab", type=str, default=None, help="Optional path to local vocab.txt for offline tokenizer")

    # Training
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--train_batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lr_moe", type=float, default=None, help="Optional higher LR for MoE-specific params; default=3x lr if None")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--early_stop_patience", type=int, default=3)
    p.add_argument("--random_init_encoder", action="store_true")
    p.add_argument("--freeze_encoder_steps", type=int, default=0, help="Freeze base encoder params for first N steps to stabilize router")

    # MoE
    p.add_argument("--disable_moe", action="store_true")
    p.add_argument("--moe_layers", type=int, default=2)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--pair_top_m", type=int, default=4)
    p.add_argument("--d_pair", type=int, default=None)
    p.add_argument("--routing_mode", type=str, default="hard_topm", choices=["hard_topm", "soft_mask", "gumbel_topm", "soft_in_S"])
    p.add_argument("--router_use_token_only", action="store_true")
    p.add_argument("--router_temperature", type=float, default=1.0)
    p.add_argument("--pair_temperature", type=float, default=1.0)
    p.add_argument("--router_temp_end", type=float, default=None, help="If set, linearly anneal router_temperature to this value over training")
    p.add_argument("--pair_temp_end", type=float, default=None, help="If set, linearly anneal pair_temperature to this value over training")
    p.add_argument("--gate_dropout", type=float, default=0.0)
    p.add_argument("--use_directional_router", action="store_true")
    p.add_argument("--use_pair_in_classifier", action="store_true", default=True)

    # Aux/directional regularization
    p.add_argument("--aux_pair_coef", type=float, default=0.01)
    p.add_argument("--aux_token_coef", type=float, default=0.01)
    p.add_argument("--directional_labels_file", type=str, default=None)
    p.add_argument("--dir_consistency_coef", type=float, default=0.0)
    p.add_argument("--dir_margin", type=float, default=1.0)
    return p.parse_args()


def build_tokenizer(args):
    if args.local_tokenizer_vocab and os.path.exists(args.local_tokenizer_vocab):
        tok = BertTokenizerFast(vocab_file=args.local_tokenizer_vocab, do_lower_case=True)
    else:
        tok = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return tok


def evaluate(model, dl, device, label_names, compute_cm=False, cm_path=None, dir_labels=None, use_directional_router: bool = False):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in tqdm(dl, desc="Eval"):
            for k in ["input_ids", "attention_mask", "labels", "e1_spans", "e2_spans"]:
                batch[k] = batch[k].to(device)
            out = model(
                **{k: batch[k] for k in ["input_ids", "attention_mask", "e1_spans", "e2_spans", "labels"]},
                direction_flag=(torch.ones(batch["labels"].size(0), device=device) if use_directional_router else None),
            )
            logits = out["logits"]
            preds = logits.argmax(dim=-1).cpu().numpy().tolist()
            y_pred.extend(preds)
            y_true.extend(batch["labels"].cpu().numpy().tolist())

    labels = sorted(list(set(y_true)))
    metrics = compute_metrics(y_true, y_pred, labels, {i: label_names[i] for i in labels})
    if dir_labels is not None and "sensitive" in dir_labels:
        sens_names = set(dir_labels["sensitive"]) if isinstance(dir_labels["sensitive"], list) else set()
        sens_ids = [i for i, n in label_names.items() if n in sens_names]
        if len(sens_ids) > 0:
            yy_true = [t for t in y_true if t in sens_ids]
            yy_pred = [p for (p, t) in zip(y_pred, y_true) if t in sens_ids]
            if len(yy_true) > 0:
                sens_metrics = compute_metrics(yy_true, yy_pred, sorted(sens_ids), {i: label_names[i] for i in sens_ids})
                metrics["macro_f1_direction_sensitive"] = sens_metrics["macro_f1"]
    if compute_cm and cm_path is not None:
        save_confusion_matrix(y_true, y_pred, labels, {i: label_names[i] for i in labels}, cm_path)
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.output_dir)
    dump_config(args.output_dir, args)

    tokenizer = build_tokenizer(args)

    # Prepare datasets
    train_ds = JsonlREDataset(args.train_file, tokenizer=tokenizer, label2id=None, max_length=args.max_length)
    label2id = train_ds.label2id
    save_label_maps(args.output_dir, label2id)
    id2label = {v: k for k, v in label2id.items()}
    valid_ds = JsonlREDataset(args.valid_file, tokenizer=tokenizer, label2id=label2id, max_length=args.max_length)
    test_ds = JsonlREDataset(args.test_file, tokenizer=tokenizer, label2id=label2id, max_length=args.max_length)

    collator = DataCollator(tokenizer)
    train_dl = DataLoader(train_ds, batch_size=args.train_batch_size, shuffle=True, collate_fn=collator)
    valid_dl = DataLoader(valid_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator)
    test_dl = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator)
    print(f"Train invalid stats: {train_ds.errors}; Valid: {valid_ds.errors}; Test: {test_ds.errors}")

    # Directional labels (optional)
    dir_labels = None
    if args.directional_labels_file and os.path.exists(args.directional_labels_file):
        try:
            with open(args.directional_labels_file, "r", encoding="utf-8") as f:
                dir_labels = json.load(f)
        except Exception:
            dir_labels = None

    # Model
    model = EntityPairMoEForRE(
        model_name_or_path=args.model_name_or_path,
        num_labels=len(label2id),
        disable_moe=args.disable_moe,
        moe_layers=args.moe_layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        pair_top_m=args.pair_top_m,
        d_pair=args.d_pair,
        routing_mode=args.routing_mode,
        router_use_token_only=args.router_use_token_only,
        router_temperature=args.router_temperature,
        pair_temperature=args.pair_temperature,
        gate_dropout=args.gate_dropout,
        use_directional_router=args.use_directional_router,
  use_pair_in_classifier=args.use_pair_in_classifier,
        random_init_encoder=args.random_init_encoder,
        moe_warm_start=True if (not args.disable_moe and args.moe_layers > 0) else False,
        moe_warm_start_bias=1.5 if (not args.disable_moe and args.moe_layers > 0) else 0.0,
    )
    # Resize embeddings for special tokens
    model.encoder.resize_token_embeddings(len(tokenizer))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    # Optimizer and scheduler
    no_decay = ["bias", "LayerNorm.weight"]
    lr_moe = args.lr_moe if args.lr_moe is not None else args.lr * 3.0
    moe_param_names = []
    for n, _ in model.named_parameters():
        if ("moe_wrappers" in n) or ("pair_mlp_for_cls" in n and args.use_pair_in_classifier is True):
            moe_param_names.append(n)
    base_decay, base_nodecay, moe_decay, moe_nodecay = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_moe = any(n.startswith(mn.split(".")[0]) or ("moe_wrappers" in n) for mn in moe_param_names) or ("moe_wrappers" in n)
        if any(nd in n for nd in no_decay):
            (moe_nodecay if is_moe else base_nodecay).append(p)
        else:
            (moe_decay if is_moe else base_decay).append(p)
    optimizer_grouped_parameters = []
    if base_decay:
        optimizer_grouped_parameters.append({"params": base_decay, "weight_decay": args.weight_decay, "lr": args.lr})
    if base_nodecay:
        optimizer_grouped_parameters.append({"params": base_nodecay, "weight_decay": 0.0, "lr": args.lr})
    if moe_decay:
        optimizer_grouped_parameters.append({"params": moe_decay, "weight_decay": args.weight_decay, "lr": lr_moe})
    if moe_nodecay:
        optimizer_grouped_parameters.append({"params": moe_nodecay, "weight_decay": 0.0, "lr": lr_moe})
    optimizer = AdamW(optimizer_grouped_parameters)
    num_training_steps = args.epochs * len(train_dl)
    num_warmup_steps = int(args.warmup_ratio * num_training_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)

    best_f1 = -1.0
    best_path = None
    patience = 0

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_dl, desc=f"Epoch {epoch}")
        for batch in pbar:
            # Optional: freeze base encoder early to stabilize routing
            if args.freeze_encoder_steps > 0 and global_step < args.freeze_encoder_steps:
                for name, param in model.named_parameters():
                    if name.startswith("encoder.") and ("moe_wrappers" not in name):
                        param.requires_grad = False
            elif args.freeze_encoder_steps > 0 and global_step == args.freeze_encoder_steps:
                for name, param in model.named_parameters():
                    if name.startswith("encoder."):
                        param.requires_grad = True
            # Temperature annealing
            if (args.router_temp_end is not None) or (args.pair_temp_end is not None):
                progress = min(1.0, (global_step + 1) / max(1, num_training_steps))
                for wrap in getattr(model, "moe_wrappers", []):
                    moe = wrap.moe_ffn
                    if args.router_temp_end is not None:
                        start = float(args.router_temperature)
                        end = float(args.router_temp_end)
                        moe.router_temperature = start + (end - start) * progress
                    if args.pair_temp_end is not None:
                        start = float(args.pair_temperature)
                        end = float(args.pair_temp_end)
                        moe.pair_temperature = start + (end - start) * progress
            for k in ["input_ids", "attention_mask", "labels", "e1_spans", "e2_spans"]:
                batch[k] = batch[k].to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.fp16):
                out = model(**{k: batch[k] for k in ["input_ids", "attention_mask", "e1_spans", "e2_spans", "labels"]}, direction_flag=torch.ones(batch["labels"].size(0), device=device) if args.use_directional_router else None)
                loss = out["loss"]
                # Add aux losses if present
                if "aux_pair" in out:
                    loss = loss + args.aux_pair_coef * out["aux_pair"] + args.aux_token_coef * out["aux_token"]
                # Directional regularization (optional)
                if args.use_directional_router and args.dir_consistency_coef > 0.0:
                    out_bwd = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        e1_spans=batch["e2_spans"],  # swap entities
                        e2_spans=batch["e1_spans"],
                        labels=batch["labels"],
                        direction_flag=torch.zeros(batch["labels"].size(0), device=device),
                        return_trace=True,
                    )
                    out_fwd = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        e1_spans=batch["e1_spans"],
                        e2_spans=batch["e2_spans"],
                        labels=batch["labels"],
                        direction_flag=torch.ones(batch["labels"].size(0), device=device),
                        return_trace=True,
                    )
                    g_fwd = out_fwd.get("trace", {}).get("g_pair")
                    g_bwd = out_bwd.get("trace", {}).get("g_pair")
                    if g_fwd is not None and g_bwd is not None:
                        # If directional labels file provided, split masks
                        if dir_labels and ("insensitive" in dir_labels or "sensitive" in dir_labels):
                            ins_names = set(dir_labels.get("insensitive", []))
                            sens_names = set(dir_labels.get("sensitive", []))
                            labels_cpu = batch["labels"].detach().cpu().numpy().tolist()
                            mask_ins = torch.ones(len(labels_cpu), device=device, dtype=torch.float)
                            if len(ins_names) > 0:
                                mask_ins = torch.tensor([1.0 if id2label[int(l)] in ins_names else 0.0 for l in labels_cpu], device=device, dtype=torch.float)
                            mask_sens = torch.tensor([1.0 if id2label[int(l)] in sens_names else 0.0 for l in labels_cpu], device=device, dtype=torch.float) if len(sens_names) > 0 else torch.zeros_like(mask_ins)
                        else:
                            mask_ins = torch.ones(g_fwd.size(0), device=device)
                            mask_sens = torch.zeros(g_fwd.size(0), device=device)
                        # Consistency for insensitive: minimize L2(g_fwd, g_bwd)
                        l2 = (g_fwd - g_bwd).pow(2).mean(dim=-1)
                        loss_ins = (l2 * mask_ins).mean()
                        # Separation for sensitive: hinge margin on L2
                        loss_sens = torch.relu(args.dir_margin - l2) * mask_sens
                        loss_sens = loss_sens.mean()
                        loss = loss + args.dir_consistency_coef * (loss_ins + loss_sens)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            desc = {"loss": float(loss.detach().cpu())}
            if "aux_pair" in out:
                desc.update({
                    "aux_pair": float(out["aux_pair"].detach().cpu()),
                    "aux_token": float(out["aux_token"].detach().cpu()),
                    "active_experts": float(out["active_experts"].detach().cpu()),
                })
            pbar.set_postfix(desc)

        # Validation
        metrics = evaluate(model, valid_dl, device, id2label, dir_labels=dir_labels, use_directional_router=args.use_directional_router)
        print(json.dumps({"epoch": epoch, **metrics}, ensure_ascii=False))
        # Early stopping on macro-F1
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            patience = 0
            best_path = os.path.join(args.output_dir, "best_ckpt.pt")
            torch.save({"model_state_dict": model.state_dict(), "label2id": label2id, "config": vars(args)}, best_path)
            save_per_class_csv(metrics["per_class"], os.path.join(args.output_dir, "valid_per_class.csv"))
        else:
            patience += 1
            if patience >= args.early_stop_patience:
                print("Early stopping triggered.")
                break

    # Test eval using best checkpoint
    if best_path is not None and os.path.exists(best_path):
        sd = torch.load(best_path, map_location="cpu")
        model.load_state_dict(sd["model_state_dict"])

    test_metrics = evaluate(model, test_dl, device, id2label, compute_cm=True, cm_path=os.path.join(args.output_dir, "confusion_matrix.csv"), dir_labels=dir_labels, use_directional_router=args.use_directional_router)
    print("Test metrics:", json.dumps(test_metrics, ensure_ascii=False))
    save_per_class_csv(test_metrics["per_class"], os.path.join(args.output_dir, "test_per_class.csv"))
    with open(os.path.join(args.output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
