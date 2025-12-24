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
        "--max_length 256 --train_batch_size 16 --eval_batch_size 32 --epochs 2 "
        "--lr 3e-5 --weight_decay 0.01 --warmup_ratio 0.1 --seed 42"
    )

    out = "runs/scibert_moe_improved"
    run(
        "python -m src.train "
        + base
        + f" --output_dir {out} --moe_layers 1 --num_experts 8 "
        + "--pair_top_m 8 --top_k 2 --routing_mode soft_in_S "
        + "--aux_pair_coef 0.002 --aux_token_coef 0.01 "
        + "--lr_moe 9e-5 --freeze_encoder_steps 500 "
        + "--router_temperature 1.2 --pair_temperature 1.2 --router_temp_end 0.7 --pair_temp_end 0.7"
    )

    run(
        f"python -m src.evaluate --model_name_or_path allenai/scibert_scivocab_uncased "
        f"--checkpoint {out}/best_ckpt.pt --file Data/Chemprot/test.jsonl --output_dir {out} --max_length 256"
    )


if __name__ == "__main__":
    main()
