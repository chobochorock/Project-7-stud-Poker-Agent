"""Exact exploitability (NashConv/2, antes) of every checkpoint policy in a run directory.

  python eval.py TREE RUN [HOLDOUT]
HOLDOUT (optional): the --holdout byte file of the run (1 = information set left out of learning). Four columns are
added: expl_bucket_held, expl_bucket_trained, expl_current_held, expl_current_trained, the shares of the bucket-average
and current policies' exploitability from the held-out and the trained information sets (performance-difference
decomposition, tree_best_response.exploitability_by_information_set; each pair sums to its exploitability).
"""
import sys, json, glob, os
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from agents.adaptive_buckets.tree_best_response import tree_levels, exploitability, exploitability_by_information_set

tree_dir, run = sys.argv[1], sys.argv[2]
held = np.fromfile(sys.argv[3], np.uint8).astype(bool) if len(sys.argv) > 3 else None
meta = json.load(open(f"{tree_dir}/meta.json")); W = meta["width"]
players = np.fromfile(f"{tree_dir}/players.bin", np.int32).astype(np.int64)
info = np.fromfile(f"{tree_dir}/info.bin", np.int32).astype(np.int64)
start = np.fromfile(f"{tree_dir}/start.bin", np.int64); deg = np.fromfile(f"{tree_dir}/degree.bin", np.int32)
edges = np.fromfile(f"{tree_dir}/edges.bin", np.int32); prob = np.fromfile(f"{tree_dir}/prob.bin")
util = np.fromfile(f"{tree_dir}/util.bin"); counts = np.fromfile(f"{tree_dir}/counts.bin", np.int32)
n = len(players); children = -np.ones((n, W), np.int64); chance = np.zeros((n, W))
for k in range(W):
    m = deg > k; children[m, k] = edges[start[m] + k]; chance[m, k] = prob[start[m] + k]
chance[players != -1] = 0
tree = (players, info, deg, children, chance, util); levels = tree_levels(tree)
log = open(f"{run}/log.csv").read().strip().splitlines()
header = log[0].split(","); rows = [dict(zip(header, r.split(","))) for r in log[1:]]
out = open(f"{run}/exploitability.csv", "w")
extra = ["expl_bucket_held", "expl_bucket_trained", "expl_current_held", "expl_current_trained"] if held is not None else []
out.write(",".join(header + ["expl_bucket_avg", "expl_true_avg", "expl_current"] + extra) + "\n")
for k, row in enumerate(rows):
    vals = []
    for kind in ("bucket", "true", "current"):
        path = f"{run}/policy_{kind}_{k}.bin"
        if not os.path.exists(path):  # pure_aswiss keeps no per-information-set average ("true"): nan
            vals.append(float("nan")); continue
        pol = np.fromfile(path).reshape(-1, W)
        vals.append(exploitability(tree, levels, pol, counts))
    parts = []
    if held is not None:
        if len(held) != len(counts): raise SystemExit(f"holdout file has {len(held)} entries, the tree {len(counts)}")
        for kind in ("bucket", "current"):
            path = f"{run}/policy_{kind}_{k}.bin"
            if not os.path.exists(path): parts += [float("nan")] * 2; continue
            share = exploitability_by_information_set(tree, levels, np.fromfile(path).reshape(-1, W), counts)
            parts += [share[held].sum(), share[~held].sum()]
    out.write(",".join([row[h] for h in header] + [f"{v:.6g}" for v in vals + parts]) + "\n"); out.flush()
    print(row["iters"], row["buckets_after"], " ".join(f"{v:.5f}" for v in vals), flush=True)
