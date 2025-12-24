import argparse
import json
import os
from collections import Counter, defaultdict

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--traces", type=str, required=True, help="Path to router_traces.jsonl")
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Aggregate expert -> labels histogram and token activation share
    expert_label_counter = defaultdict(Counter)
    expert_token_share = Counter()

    with open(args.traces, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            label = obj.get("pred") or obj.get("gold")
            share = obj.get("token_expert_share")
            if share:
                for eid, v in enumerate(share):
                    expert_label_counter[eid][label] += v
                    expert_token_share[eid] += v

    # Prepare CSVs
    rows = []
    for eid, ctr in expert_label_counter.items():
        top = ctr.most_common(10)
        rows.append({
            "expert": eid,
            "top_labels": "; ".join([f"{l}:{c:.2f}" for l, c in top])
        })
    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, "expert_label_histogram.csv"), index=False)

    rows2 = []
    total_share = sum(expert_token_share.values()) + 1e-8
    for eid, v in sorted(expert_token_share.items()):
        rows2.append({"expert": eid, "token_share": v / total_share})
    pd.DataFrame(rows2).to_csv(os.path.join(args.output_dir, "expert_top_tokens.csv"), index=False)


if __name__ == "__main__":
    main()

