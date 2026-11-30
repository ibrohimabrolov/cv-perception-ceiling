"""Collect all runs into tables and figures (step 7).

Uncertainty: mean ± SD over training seeds; 95% CI by bootstrapping test LAYOUTS (1000 resamples) on the
seed-averaged per-layout accuracy, so the CI reflects variation across mazes, not across frames of one maze.
"""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "../results"; F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
rng = np.random.default_rng(0)
runs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{R}/runs/*.json") if not p.endswith("_closedloop.json")}
ceil = {os.path.basename(p)[5:-5]: json.load(open(p)) for p in glob.glob(f"{R}/ceil_*.json")}
TASKS = {"simple": "SimpleCrossing S9N1", "lava1": "LavaCrossing S9N1", "lava2": "LavaCrossing S9N2"}


def group(prefix, test="test"):
    rs = [r for n, r in runs.items() if n.startswith(prefix + "_s") and test in r["test"]]
    if not rs:
        return None
    accs = np.array([r["test"][test]["acc"] for r in rs])
    lay = np.array(rs[0]["test"][test]["layout"])
    corr = np.mean([r["test"][test]["correct"] for r in rs], axis=0)
    ul = np.unique(lay); per = np.array([corr[lay == u].mean() for u in ul]); w = np.array([(lay == u).sum() for u in ul])
    boots = []
    for _ in range(1000):
        i = rng.integers(len(ul), size=len(ul)); boots.append((per[i] * w[i]).sum() / w[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": accs.mean(), "sd": accs.std(ddof=1) if len(accs) > 1 else 0.0, "n": len(accs), "ci": (lo, hi),
            "per_sample": corr, "layout": lay}


def fmt(g):
    return "—" if g is None else f"{100*g['mean']:.1f} ± {100*g['sd']:.1f} [{100*g['ci'][0]:.1f}, {100*g['ci'][1]:.1f}] (n={g['n']})"


lines = ["# Results", "", "Accuracy = share of test frames where the predicted action is in the BFS-optimal set. "
         "Format: mean ± SD over seeds [95% layout-bootstrap CI] (n seeds). Ceilings are exact upper bounds for the given input length.", ""]

# ---- Table 1: main comparison
lines += ["## Table 1 — Main comparison (7×7 view, ε = 0.25, 200 unseen layouts)", "",
          "| Task | Majority | Lookup (1 frame) | Linear (1 frame) | CNN 1 frame | **Ceiling 1 frame** | gap to ceiling (pp) | CNN 4 frames | Ceiling 4 frames (coverage) |",
          "|---|---|---|---|---|---|---|---|---|"]
main = {}
for t, name in TASKS.items():
    c = ceil.get(f"{t}_v7_test"); g1 = group(f"main_{t}_k1"); g4 = group(f"main_{t}_k4"); gl = group(f"linear_{t}_k1")
    main[t] = (c, g1, g4, gl)
    if c is None or g1 is None:
        continue
    gap = 100 * (c["ceiling_k1"] - g1["mean"])
    lines.append(f"| {name} | {100*c['majority']:.1f} | {100*c['lookup_k1']:.1f} | {fmt(gl)} | {fmt(g1)} | **{100*c['ceiling_k1']:.1f}** | {gap:.1f} | {fmt(g4)} | {100*c['ceiling_k4']:.1f} ({100*c['coverage_k4']:.0f}%) |")
lines.append("")

# ---- H2: does history beat the single-frame ceiling?
lines += ["## H2 — Does a 4-frame history exceed the single-frame ceiling?", "",
          "| Task / test | CNN 4 frames | Ceiling 1 frame | difference (pp) | CI of CNN-4 above ceiling? |", "|---|---|---|---|---|"]
for t, name in TASKS.items():
    for test, label in [("test", "ε = 0.25"), ("eps05", "ε = 0.5 (stress)")]:
        c = ceil.get(f"{t}_v7_{'test' if test == 'test' else 'test_eps05'}"); g4 = group(f"main_{t}_k4", test)
        if c is None or g4 is None:
            continue
        d = 100 * (g4["mean"] - c["ceiling_k1"])
        lines.append(f"| {name}, {label} | {fmt(g4)} | {100*c['ceiling_k1']:.1f} | {d:+.1f} | {'yes' if g4['ci'][0] > c['ceiling_k1'] else 'no'} |")
lines.append("")

# ---- Covered-subset check: compare only on test frames whose single-frame input occurs >= 5 times (reliable ceiling)
lines += ["## Covered-subset check (frames whose 1-frame input occurs ≥ 5 times in train+test)", "",
          "| Task / test | covered share | Ceiling 1 frame (covered) | CNN 1 frame (covered) | gap (pp) | CNN 4 frames (covered) | 4-frame minus ceiling (pp) |", "|---|---|---|---|---|---|---|"]
cov_rows = {}
for t, name in TASKS.items():
    for test, cname, label in [("test", "test", "ε = 0.25"), ("eps05", "test_eps05", "ε = 0.5")]:
        c = ceil.get(f"{t}_v7_{cname}"); g1 = group(f"main_{t}_k1", test); g4 = group(f"main_{t}_k4", test)
        if not (c and g1 and g4 and "per_sample_covered_k1" in c):
            continue
        m = np.array(c["per_sample_covered_k1"], bool); ce = np.array(c["per_sample_ceiling_k1"])[m].mean()
        a1 = g1["per_sample"][m].mean(); a4 = g4["per_sample"][m].mean()
        cov_rows[(t, test)] = (m.mean(), ce, a1, a4)
        lines.append(f"| {name}, {label} | {100*m.mean():.0f}% | {100*ce:.1f} | {100*a1:.1f} | {100*(ce-a1):.1f} | {100*a4:.1f} | {100*(a4-ce):+.1f} |")
lines.append("")

# ---- Table 2: view size (ablation, lava1)
lines += ["## Table 2 — View size (LavaCrossing S9N1)", "",
          "| View | Ceiling 1 frame | CNN 1 frame | gap (pp) | CNN 4 frames | gain of history (pp) |", "|---|---|---|---|---|---|"]
vs = {}
for v in (7, 5, 3):
    c = ceil.get(f"lava1_v{v}_test")
    g1 = group("main_lava1_k1") if v == 7 else group(f"abl_view{v}_k1")
    g4 = group("main_lava1_k4") if v == 7 else group(f"abl_view{v}_k4")
    vs[v] = (c, g1, g4)
    if c and g1 and g4:
        lines.append(f"| {v}×{v} | {100*c['ceiling_k1']:.1f} | {fmt(g1)} | {100*(c['ceiling_k1']-g1['mean']):.1f} | {fmt(g4)} | {100*(g4['mean']-g1['mean']):+.1f} |")
lines.append("")

# ---- Table 3: other ablations
lines += ["## Table 3 — Other ablations (LavaCrossing S9N1, 7×7)", "", "| Setting | Accuracy |", "|---|---|"]
for label, pre in [("CNN, 1 frame, 2000 layouts (main)", "main_lava1_k1"), ("CNN, 2 frames", "abl_view7_k2"), ("CNN, 4 frames", "main_lava1_k4"),
                   ("Symbolic input (one-hot grid), 1 frame", "abl_sym_k1"), ("CNN, 1 frame, 100 layouts (same epochs as main)", "abl_data100_k1"), ("CNN, 1 frame, 100 layouts (≈ same gradient steps, patience 10)", "abl_steps100_k1"), ("CNN, 1 frame, 500 layouts (same epochs)", "abl_data500_k1"), ("CNN, 1 frame, 500 layouts (≈ same gradient steps, patience 10)", "abl_steps500_k1")]:
    lines.append(f"| {label} | {fmt(group(pre))} |")
lines.append("")

# ---- Table 4: zero-shot
lines += ["## Table 4 — Zero-shot to the larger maze (trained on LavaCrossing S9N1 + S9N2)", "",
          "| Model | S9N1 test | S9N2 test | **S11N5 (unseen size)** |", "|---|---|---|---|"]
zs = {}
for k in (1, 4):
    zs[k] = {t: group(f"zeroshot_k{k}", t) for t in ["lava1", "lava2", "s11n5"]}
    lines.append(f"| CNN {k} frame{'s' if k > 1 else ''} | {fmt(zs[k]['lava1'])} | {fmt(zs[k]['lava2'])} | {fmt(zs[k]['s11n5'])} |")
lines.append("")

# ---- closed loop
cl = defaultdict(list)
for p in glob.glob(f"{R}/runs/main_*_closedloop.json"):
    j = json.load(open(p)); n = os.path.basename(p).split("_")
    cl[(n[1], n[2])].append(j)
if cl:
    lines += ["## Table 5 — Closed loop (greedy policy, 100 unseen layouts per task)", "",
              "| Task | Model | Success | Lava death | Timeout | SPL |", "|---|---|---|---|---|---|"]
    for t, name in TASKS.items():
        for k in ("k1", "k4"):
            js = cl.get((t, k))
            if not js:
                continue
            m = lambda key: (100 * np.mean([j[key] for j in js]), 100 * np.std([j[key] for j in js], ddof=1) if len(js) > 1 else 0)
            lines.append(f"| {name} | CNN {k[1]} frame(s) | {m('success')[0]:.1f} ± {m('success')[1]:.1f} | {m('lava')[0]:.1f} | {m('timeout')[0]:.1f} | {m('spl')[0]/100:.3f} |")
    lines.append("")

open(f"{R}/RESULTS.md", "w").write("\n".join(lines))
print("\n".join(lines))

# ---------------- figures
C = {"maj": "#B8BEC6", "look": "#8FA6BF", "lin": "#6C8EAD", "cnn1": "#1F7A8C", "ceil": "#1B3A5C", "cnn4": "#E07A2E"}
fig, ax = plt.subplots(figsize=(10, 4.2))
xs = np.arange(len(TASKS)); wbar = 0.13
for i, (key, label) in enumerate([("maj", "Majority"), ("look", "Lookup (1 fr.)"), ("lin", "Linear (1 fr.)"), ("cnn1", "CNN 1 frame"), ("ceil", "Ceiling 1 frame"), ("cnn4", "CNN 4 frames")]):
    vals, errs = [], []
    for t in TASKS:
        c, g1, g4, gl = main[t]
        v = {"maj": c and c["majority"], "look": c and c["lookup_k1"], "ceil": c and c["ceiling_k1"],
             "lin": gl and gl["mean"], "cnn1": g1 and g1["mean"], "cnn4": g4 and g4["mean"]}[key]
        e = {"lin": gl, "cnn1": g1, "cnn4": g4}.get(key)
        vals.append(100 * (v or 0)); errs.append(100 * e["sd"] if e else 0)
    ax.bar(xs + (i - 2.5) * wbar, vals, wbar, yerr=errs, color=C[key], label=label, capsize=2)
ax.set_xticks(xs); ax.set_xticklabels(TASKS.values()); ax.set_ylim(60, 100); ax.set_ylabel("optimal-action accuracy (%)")
ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False); ax.grid(axis="y", alpha=.3)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{F}/fig1_main.png", dpi=160); plt.close()

if all(vs[v][0] and vs[v][1] and vs[v][2] for v in vs):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    vv = [7, 5, 3]
    ax.plot(vv, [100 * vs[v][0]["ceiling_k1"] for v in vv], "-o", color=C["ceil"], label="ceiling, 1 frame")
    ax.errorbar(vv, [100 * vs[v][1]["mean"] for v in vv], yerr=[100 * vs[v][1]["sd"] for v in vv], fmt="-s", color=C["cnn1"], label="CNN, 1 frame", capsize=3)
    ax.errorbar(vv, [100 * vs[v][2]["mean"] for v in vv], yerr=[100 * vs[v][2]["sd"] for v in vv], fmt="-^", color=C["cnn4"], label="CNN, 4 frames", capsize=3)
    ax.set_xticks(vv); ax.set_xticklabels([f"{v}×{v}" for v in vv]); ax.invert_xaxis()
    ax.set_xlabel("egocentric view size"); ax.set_ylabel("optimal-action accuracy (%)"); ax.grid(alpha=.3); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{F}/fig2_view_size.png", dpi=160); plt.close()

if cl:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    labels, succ, lava, tout = [], [], [], []
    for t, name in TASKS.items():
        for k in ("k1", "k4"):
            js = cl.get((t, k))
            if js:
                labels.append(f"{name.split()[0][:6]} {name.split()[1]}\n{k[1]} fr.")
                succ.append(100 * np.mean([j["success"] for j in js])); lava.append(100 * np.mean([j["lava"] for j in js])); tout.append(100 * np.mean([j["timeout"] for j in js]))
    x = np.arange(len(labels))
    ax.bar(x, succ, color=C["cnn1"], label="success"); ax.bar(x, lava, bottom=succ, color="#C0392B", label="lava death")
    ax.bar(x, tout, bottom=np.array(succ) + np.array(lava), color="#B8BEC6", label="timeout")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("% of 100 unseen layouts"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{F}/fig3_closed_loop.png", dpi=160); plt.close()
print("figures written")
