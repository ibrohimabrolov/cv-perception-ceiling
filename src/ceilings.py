"""Observation-aliasing ceilings and non-learned baselines.

Ceiling (k frames): group samples with identical input (symbolic view of the last k frames; the RGB render is a
deterministic function of it). For each group the best single action is the one contained in the most optimal sets.
Fitted on train+test pooled and scored on test, this is the best accuracy ANY k-frame decision rule can reach on
this state distribution (an upper bound; reliable only where groups are well populated, reported as 'coverage').
Baselines: majority action (train), lookup table fitted on train only (unseen inputs -> majority).
Usage: python ceilings.py TASK VIEW   (reads ../data/{TASK}_v{VIEW}_{train,test}.npz)
"""
import sys, json
from collections import defaultdict, Counter
import numpy as np


def keys(d, k):
    sym = d["sym"].reshape(len(d["sym"]), -1)
    if k == 1:
        return [r.tobytes() for r in sym]
    h = d["hist"][:, -k:]
    return [sym[row].tobytes() for row in h]


def best_actions(key_list, masks):
    cnt = defaultdict(lambda: np.zeros(3, int)); size = Counter()
    for kk, m in zip(key_list, masks):
        cnt[kk] += m; size[kk] += 1
    return {kk: int(np.argmax(v)) for kk, v in cnt.items()}, size


def evaluate(task, view, test_name="test"):
    tr = np.load(f"../data/{task}_v{view}_train.npz"); te = np.load(f"../data/{task}_v{view}_{test_name}.npz")
    out = {"task": task, "view": view, "test": test_name, "n_train": len(tr["mask"]), "n_test": len(te["mask"])}
    maj = int(np.argmax(tr["mask"].sum(0)))
    out["majority"] = float(te["mask"][:, maj].mean())
    for k in (1, 2, 4):
        ktr, kte = keys(tr, k), keys(te, k)
        pooled, size = best_actions(ktr + kte, np.concatenate([tr["mask"], te["mask"]]))
        hit = np.array([te["mask"][i, pooled[kk]] for i, kk in enumerate(kte)])
        cov = np.mean([size[kk] >= 5 for kk in kte])
        look, _ = best_actions(ktr, tr["mask"])
        lk = np.array([te["mask"][i, look.get(kk, maj)] for i, kk in enumerate(kte)])
        seen = np.mean([kk in look for kk in kte])
        out[f"ceiling_k{k}"] = float(hit.mean()); out[f"coverage_k{k}"] = float(cov)
        out[f"lookup_k{k}"] = float(lk.mean()); out[f"lookup_seen_k{k}"] = float(seen)
        out[f"distinct_train_k{k}"] = len(set(ktr))
        if k == 1:
            out["per_sample_ceiling_k1"] = hit.astype(int).tolist()
            out["per_sample_covered_k1"] = [int(size[kk] >= 5) for kk in kte]
    return out


if __name__ == "__main__":
    task, view = sys.argv[1], int(sys.argv[2]); test_name = sys.argv[3] if len(sys.argv) > 3 else "test"
    r = evaluate(task, view, test_name)
    json.dump(r, open(f"../results/ceil_{task}_v{view}_{test_name}.json", "w"))
    print(f"{task:7s} v{view} {test_name:10s} majority {r['majority']:.3f} | " + " | ".join(
        f"k{k}: ceiling {r[f'ceiling_k{k}']:.3f} (cov {r[f'coverage_k{k}']:.2f}) lookup {r[f'lookup_k{k}']:.3f} (seen {r[f'lookup_seen_k{k}']:.2f})" for k in (1, 2, 4)))
