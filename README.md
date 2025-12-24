# Two-Stage Entity-Pair Routed MoE for Biomedical Relation Extraction

Assumptions (defaults implemented):
- Encoder defaults to `allenai/scibert_scivocab_uncased`. If the environment is offline, use `--random_init_encoder` and a local tokenizer vocab via `--local_tokenizer_vocab`.
- Gumbel-Softmax routing is implemented as a stochastic top-m selector; it behaves like `hard_topm` at inference.
- Directional regularization via `--directional_labels_file` is optional and defaults to disabled.

Overview:
This repo implements a SciBERT-based relation extractor with a Two-Stage Entity-Pair Routed Mixture-of-Experts (MoE) that replaces only the final N FFN layers. Stage-1 routes per-sample using an entity-pair embedding; Stage-2 routes per-token within the candidate experts. It includes load-balancing auxiliary losses, directional router option, ablations, evaluation, and analysis scripts.

Data Format (JSONL, strictly supported):
- text: contains two entity markers:
  - entity1: `<< ... >>`
  - entity2: `[[ ... ]]`
- label: relation class string
- metadata: ignored

Preprocessing and spans:
- Replace markers with special tokens: `<<`→`[E1_START]`, `>>`→`[E1_END]`, `[[`→`[E2_START]`, `]]`→`[E2_END]`.
- Tokenizer adds these tokens and model resizes embeddings.
- After tokenization, locate spans by token ids and compute entity vectors by mean-pooling token embeddings between markers.
- Robust to extra spaces inside markers (e.g., `<<  a  >>`). Invalid or empty spans are counted and optionally filtered.

Two-Stage Routing (core):
- Pair embedding p: p_raw = concat(e1, e2, e1*e2, e1-e2); MLP to dimension d_pair.
- Stage-1 (Pair → Expert set): g_pair = softmax(W_pair(p)/T_pair); select top-m experts S (hard, soft-mask, or gumbel_topm).
- Stage-2 (Token → Experts in S): for each token h_i, router sees concat(h_i, p) (or only h_i if ablation). Compute gates within S and pick top-k experts per token. Aggregate expert outputs weighted by gates. Only experts in S are computed in `hard_topm` to save compute; logs print the active experts per batch.

Directional Router (optional):
- Enable with `--use_directional_router`. Implemented as shared router with direction bit concatenated to p.
- Optional regularization via `--directional_labels_file`, `--dir_consistency_coef`, `--dir_margin` (disabled by default).

Classification head:
- Baseline: CLS → MLP → logits.
- Proposed: concat(CLS, p) → MLP → logits (toggle with `--use_pair_in_classifier`).

Auxiliary load-balancing losses:
- Pair-load balance: encourage uniform expert selection across batch (MSE to 1/E) using g_pair (or top-m mask in hard mode).
- Token-load balance: encourage uniform token top-1 assignment distribution (MSE to 1/E).
- Total loss: CE + `aux_pair_coef` * L_pair + `aux_token_coef` * L_token + optional directional regularization.

Repo Structure:
- `src/`
  - `data.py`: JSONL dataset, marker replacement, tokenizer, span indices.
  - `modeling_moe.py`: Two-Stage Router, MoE-FFN, aux losses.
  - `model.py`: SciBERT wrapper, replace last N FFNs, classifier.
  - `train.py`: Training CLI.
  - `evaluate.py`: Evaluation CLI.
  - `metrics.py`: accuracy, macro-F1, per-class, confusion matrix.
  - `utils.py`: seed, IO, logging, config.
- `analysis/`
  - `dump_router_traces.py`: dump routing traces on test set.
  - `expert_report.py`: expert specialization summary.
- `configs/`
  - `example_scibert_two_stage_moe.json`
- `tests/`
  - `test_spans_and_forward.py`: unit test for spans and forward.
  - `toy_vocab.txt`: local tiny vocab to run tests offline.

Installation:
- Python 3.9+
- pip install -r requirements.txt

Data preparation:
- JSONL examples (train/valid/test), each line:
  {"text": "<< ... >> ... [[ ... ]] ...", "label": "REL", "metadata": []}

Training (typical):
- Hard top-m two-stage MoE (SciBERT):
  python -m src.train \
    --model_name_or_path allenai/scibert_scivocab_uncased \
    --train_file data/train.jsonl --valid_file data/valid.jsonl --test_file data/test.jsonl \
    --output_dir runs/scibert_two_stage_moe \
    --moe_layers 2 --num_experts 8 --pair_top_m 4 --top_k 2 --routing_mode hard_topm \
    --train_batch_size 16 --eval_batch_size 32 --epochs 5 --lr 3e-5 --warmup_ratio 0.1

Offline note:
- Use `--random_init_encoder` and `--local_tokenizer_vocab tests/toy_vocab.txt` to run without downloads.

Evaluation:
- After training, best checkpoint is saved to `best_ckpt.pt`.
- Evaluate any file:
  python -m src.evaluate \
    --model_name_or_path allenai/scibert_scivocab_uncased \
    --checkpoint runs/scibert_two_stage_moe/best_ckpt.pt \
    --file data/test.jsonl --output_dir runs/scibert_two_stage_moe

Analysis:
- Dump router traces:
  python analysis/dump_router_traces.py \
    --model_name_or_path allenai/scibert_scivocab_uncased \
    --checkpoint runs/scibert_two_stage_moe/best_ckpt.pt \
    --test_file data/test.jsonl --output_dir runs/scibert_two_stage_moe
- Summarize expert specialization:
  python analysis/expert_report.py \
    --traces runs/scibert_two_stage_moe/router_traces.jsonl \
    --output_dir runs/scibert_two_stage_moe

Ablations (all runnable):
- 1) Baseline (no MoE): add `--disable_moe`.
- 2) Token-only MoE router: add `--router_use_token_only`.
- 3) Single-stage pair-routed (skip Stage-1): set `--pair_top_m` to the total number of experts and `--routing_mode soft_mask` (acts as global soft gating with p).
- 4) Two-stage pair-routed (hard_topm): default as above.
- 5) Two-stage + directional router: add `--use_directional_router` and optionally `--directional_labels_file` with `--dir_consistency_coef` and `--dir_margin`.
- 6) soft_mask routing: set `--routing_mode soft_mask`.

Directional metrics:
- If you provide `--directional_labels_file`, you can post-filter metrics to compute macro-F1 on the subset of direction-sensitive labels.

Two-Stage Routing Pseudocode:
1) p_raw = [e1, e2, e1*e2, e1-e2]; p = MLP(p_raw)
2) g_pair = softmax(W_pair([p; dir])/T_pair); S = top_m(g_pair)
3) for each token h_i:
   - r_i = [h_i; p] (or h_i)
   - logits = W_token(r_i)
   - gates = softmax(mask_S(logits)/T_token); choose top_k within S
   - moe_out_i = sum_k gate_k * Expert_k(h_i)
4) h_i = h_i + dropout(moe_out_i); LayerNorm as in BERT

Compute saving in hard_topm:
- Only experts in S are computed per batch (union across samples). Training logs print `active_experts` each step to verify reduced compute vs. E.

Default Hyperparameters:
- encoder: `allenai/scibert_scivocab_uncased`
- max_length=256, batch sizes: train=16/eval=32, lr=3e-5, weight_decay=0.01, epochs=5, warmup_ratio=0.1, seed=42
- moe_layers=2, num_experts=8, top_k=2, pair_top_m=4, routing_mode=hard_topm, router_temperature=1.0, pair_temperature=1.0, gate_dropout=0.0
- aux_pair_coef=0.01, aux_token_coef=0.01, use_pair_in_classifier=True, use_directional_router=False

Unit Test:
- `tests/test_spans_and_forward.py` validates special-token spans and a forward pass with random-initialized encoder and local toy vocab.

