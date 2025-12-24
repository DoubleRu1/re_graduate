import os
import subprocess
import sys


def run(cmd):
    print("\n>>>", cmd)
    ret = subprocess.run(cmd, shell=True)
    if ret.returncode != 0:
        print(f"Command failed with code {ret.returncode}")
        sys.exit(ret.returncode)


def main():
    os.makedirs("runs", exist_ok=True)
    base = (
        "--model_name_or_path allenai/scibert_scivocab_uncased "
        "--train_file Data/Chemprot/train.jsonl --valid_file Data/Chemprot/dev.jsonl --test_file Data/Chemprot/test.jsonl "
        "--max_length 256 --train_batch_size 16 --eval_batch_size 32 --epochs 5 --lr 3e-5 --weight_decay 0.01 --warmup_ratio 0.1 --seed 42"
    )

    # 1) Baseline
    run(f"python -m src.train {base} --output_dir runs/scibert_baseline --disable_moe")

    # 2) Token-only MoE
    run(f"python -m src.train {base} --output_dir runs/scibert_token_only_moe --moe_layers 2 --num_experts 8 --pair_top_m 4 --top_k 2 --routing_mode hard_topm --router_use_token_only --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # 3) Single-stage soft mask
    run(f"python -m src.train {base} --output_dir runs/scibert_single_stage_soft --moe_layers 2 --num_experts 8 --pair_top_m 8 --top_k 2 --routing_mode soft_mask --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # 4) Two-stage hard_topm
    run(f"python -m src.train {base} --output_dir runs/scibert_two_stage_hard --moe_layers 2 --num_experts 8 --pair_top_m 4 --top_k 2 --routing_mode hard_topm --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # 5) Two-stage + directional router
    run(f"python -m src.train {base} --output_dir runs/scibert_two_stage_dir --moe_layers 2 --num_experts 8 --pair_top_m 4 --top_k 2 --routing_mode hard_topm --use_directional_router --aux_pair_coef 0.01 --aux_token_coef 0.01 --dir_consistency_coef 0.0 --directional_labels_file configs/directional_labels.json")

    # 6) Soft_mask routing control
    run(f"python -m src.train {base} --output_dir runs/scibert_soft_mask --moe_layers 2 --num_experts 8 --pair_top_m 4 --top_k 2 --routing_mode soft_mask --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # Evaluate all
    for name in [
        "scibert_baseline",
        "scibert_token_only_moe",
        "scibert_single_stage_soft",
        "scibert_two_stage_hard",
        "scibert_two_stage_dir",
        "scibert_soft_mask",
    ]:
        use_dir = "--use_directional_router" if name == "scibert_two_stage_dir" else ""
        run(
            f"python -m src.evaluate --model_name_or_path allenai/scibert_scivocab_uncased --checkpoint runs/{name}/best_ckpt.pt --file data/test.jsonl --output_dir runs/{name} --max_length 128 --directional_labels_file configs/directional_labels.json {use_dir}"
        )

    # Analysis on two-stage hard
    run(
        "python analysis/dump_router_traces.py --model_name_or_path allenai/scibert_scivocab_uncased --checkpoint runs/scibert_two_stage_hard/best_ckpt.pt --test_file data/test.jsonl --output_dir runs/scibert_two_stage_hard --max_length 128"
    )
    run("python analysis/expert_report.py --traces runs/scibert_two_stage_hard/router_traces.jsonl --output_dir runs/scibert_two_stage_hard")


if __name__ == "__main__":
    main()
