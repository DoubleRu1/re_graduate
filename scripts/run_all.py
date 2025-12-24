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
    base = "--model_name_or_path unused --train_file data/train.jsonl --valid_file data/valid.jsonl --test_file data/test.jsonl --max_length 64 --train_batch_size 2 --eval_batch_size 2 --epochs 2 --lr 5e-4 --warmup_ratio 0.0 --seed 42 --random_init_encoder --local_tokenizer_vocab tests/toy_vocab.txt"

    # 1) Baseline
    run(f"python -m src.train {base} --output_dir runs/baseline --disable_moe")

    # 2) Token-only MoE
    run(f"python -m src.train {base} --output_dir runs/token_only_moe --moe_layers 1 --num_experts 4 --pair_top_m 2 --top_k 2 --routing_mode hard_topm --router_use_token_only --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # 3) Single-stage soft mask
    run(f"python -m src.train {base} --output_dir runs/single_stage_soft --moe_layers 1 --num_experts 4 --pair_top_m 4 --top_k 2 --routing_mode soft_mask --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # 4) Two-stage hard_topm
    run(f"python -m src.train {base} --output_dir runs/two_stage_hard --moe_layers 1 --num_experts 4 --pair_top_m 2 --top_k 2 --routing_mode hard_topm --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # 5) Two-stage + directional router
    run(f"python -m src.train {base} --output_dir runs/two_stage_dir --moe_layers 1 --num_experts 4 --pair_top_m 2 --top_k 2 --routing_mode hard_topm --use_directional_router --aux_pair_coef 0.01 --aux_token_coef 0.01 --dir_consistency_coef 0.0 --directional_labels_file configs/directional_labels.json")

    # 6) Soft_mask routing control
    run(f"python -m src.train {base} --output_dir runs/soft_mask --moe_layers 1 --num_experts 4 --pair_top_m 2 --top_k 2 --routing_mode soft_mask --aux_pair_coef 0.01 --aux_token_coef 0.01")

    # Evaluate all
    for name in ["baseline", "token_only_moe", "single_stage_soft", "two_stage_hard", "two_stage_dir", "soft_mask"]:
        use_dir = "--use_directional_router" if name == "two_stage_dir" else ""
        run(f"python -m src.evaluate --model_name_or_path unused --checkpoint runs/{name}/best_ckpt.pt --file data/test.jsonl --output_dir runs/{name} --local_tokenizer_vocab tests/toy_vocab.txt --max_length 64 --directional_labels_file configs/directional_labels.json {use_dir}")

    # Analysis on two-stage hard
    run("python analysis/dump_router_traces.py --model_name_or_path unused --checkpoint runs/two_stage_hard/best_ckpt.pt --test_file data/test.jsonl --output_dir runs/two_stage_hard --local_tokenizer_vocab tests/toy_vocab.txt --max_length 64")
    run("python analysis/expert_report.py --traces runs/two_stage_hard/router_traces.jsonl --output_dir runs/two_stage_hard")


if __name__ == "__main__":
    main()
