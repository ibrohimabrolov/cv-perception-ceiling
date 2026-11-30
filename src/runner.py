"""Run the experiment grid with 2 workers; finished runs (existing .json) are skipped, so it can be restarted safely."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
D, R = "../data", "../results/runs"
jobs = []
def job(name, train, val, tests, **kw):
    out = f"{R}/{name}.json"
    if os.path.exists(out):
        return
    cmd = ["python3", "train.py", "--train", *train, "--val", *val, "--test", *tests, "--out", out]
    for k, v in kw.items():
        cmd += [f"--{k}", str(v)]
    jobs.append((name, cmd))
T = {t: (f"{D}/{t}_v7_train.npz", f"{D}/{t}_v7_val.npz") for t in ["simple", "lava1", "lava2"]}
# 1) main comparison: 3 tasks x {1, 4 frames} x 5 seeds, plus the linear baseline
for t in T:
    tests = [f"test={D}/{t}_v7_test.npz", f"eps05={D}/{t}_v7_test_eps05.npz"]
    for seed in range(5):
        for k in (1, 4):
            job(f"main_{t}_k{k}_s{seed}", [T[t][0]], [T[t][1]], tests, model="cnn", k=k, seed=seed)
    job(f"linear_{t}_k1_s0", [T[t][0]], [T[t][1]], tests, model="linear", k=1, seed=0)
# 2) zero-shot to the larger maze: train on S9N1 + S9N2 lava, test on S11N5
for seed in range(3):
    for k in (1, 4):
        job(f"zeroshot_k{k}_s{seed}", [T["lava1"][0], T["lava2"][0]], [T["lava1"][1], T["lava2"][1]],
            [f"s11n5={D}/lava5_s11_v7_test.npz", f"lava1={D}/lava1_v7_test.npz", f"lava2={D}/lava2_v7_test.npz"], model="cnn", k=k, seed=seed)
# 3) ablations on LavaCrossingS9N1
for seed in range(3):
    for v in (5, 3):
        for k in (1, 4):
            job(f"abl_view{v}_k{k}_s{seed}", [f"{D}/lava1_v{v}_train.npz"], [f"{D}/lava1_v{v}_val.npz"], [f"test={D}/lava1_v{v}_test.npz"], model="cnn", k=k, seed=seed)
    job(f"abl_view7_k2_s{seed}", [T["lava1"][0]], [T["lava1"][1]], [f"test={D}/lava1_v7_test.npz"], model="cnn", k=2, seed=seed)
    job(f"abl_sym_k1_s{seed}", [T["lava1"][0]], [T["lava1"][1]], [f"test={D}/lava1_v7_test.npz"], model="symcnn", k=1, seed=seed)
    for n in (100, 500):
        job(f"abl_data{n}_k1_s{seed}", [T["lava1"][0]], [T["lava1"][1]], [f"test={D}/lava1_v7_test.npz"], model="cnn", k=1, seed=seed, n_layouts=n)
print(f"{len(jobs)} jobs to run", flush=True)
env = dict(os.environ, THREADS="1")
def run(j):
    name, cmd = j
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    last = [l for l in r.stdout.splitlines() if not l.startswith("  epoch")]
    print(last[-1] if last else f"{name} FAILED: {r.stderr[-300:]}", flush=True)
with ThreadPoolExecutor(2) as ex:
    list(ex.map(run, jobs))
print("ALL DONE", flush=True)
