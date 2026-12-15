# How much does one view decide the next step?
**A perception ceiling for egocentric navigation in hazardous grid mazes**

Final research project · Computer Vision (4-COV-10-413) · Ibrohim Abrolov (230129), CS-2 23

📄 Report: [`report/CV_Final_Report_230129_Abrolov.pdf`](report/CV_Final_Report_230129_Abrolov.pdf) · 🖼 Poster: [`report/CV_Final_Poster_230129_Abrolov.pdf`](report/CV_Final_Poster_230129_Abrolov.pdf) · 🎬 Demo video: [`report/CV_Final_Demo_230129_Abrolov.mp4`](report/CV_Final_Demo_230129_Abrolov.mp4) · 📊 All numbers: [`results/RESULTS.md`](results/RESULTS.md)

**Live demo (3 min, no install):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ibrohimabrolov/cv-perception-ceiling/blob/main/demo.ipynb) — runs the trained models on mazes they have never seen.

---

## Question
An agent in a [Minigrid](https://minigrid.farama.org) crossing maze sees only the k×k tiles in front of it. When it fails, is that because it **did not learn**, or because the image **did not contain** the information needed?

Because Minigrid states can be enumerated, the best accuracy *any* policy that sees only its last k views can reach — the **observation-aliasing ceiling** — can be computed exactly. A CNN trained to imitate shortest-path actions is then measured against that limit.

## Main results (7×7 view, 200 unseen layouts per task, 5 seeds)

| Task | Majority | CNN, 1 frame | **Ceiling, 1 frame** | CNN, 4 frames |
|---|---|---|---|---|
| SimpleCrossing S9N1 | 71.5 | 93.4 ± 0.4 | **94.4** | 96.3 ± 0.2 |
| LavaCrossing S9N1 | 72.7 | 94.2 ± 0.3 | **94.9** | 96.8 ± 0.4 |
| LavaCrossing S9N2 | 68.5 | 93.1 ± 1.2 | **96.1** | 95.9 ± 0.4 |

- **H1 supported:** the single-frame CNN stays within 0.7–2.9 pp of the ceiling, so its remaining errors are perception-limited.
- **H2 supported on S9N1, not on S9N2:** four frames exceed the single-frame ceiling by 1.9 pp on both S9N1 tasks; the gain is larger with smaller views (+2.6 pp at 7×7, +4.8 pp at 5×5, +3.3 pp at 3×3).
- **Generalisation:** zero-shot on the larger S11N5 maze, 91.6% (1 frame) and 95.1% (4 frames) vs 75.9% for a lookup table.
- **Closed loop:** 88–98% success on 100 unseen layouts; history lifts S9N2 success from 88% to 98% by removing timeouts.

<p align="center"><img src="results/figures/fig1_main.png" width="760"><br><img src="results/figures/fig2_view_size.png" width="420"></p>

## Failure cases
- On the S9N1 tasks, **79–85%** of single-frame errors fall on *aliased* frames, which no single-frame rule can solve; four frames solve **56–60%** of those frames.
- Closed-loop failures are loops (timeouts) and isolated fatal steps into lava; four frames fix both in the examples below.

<p align="center"><img src="results/figures/fig4_aliasing.png" width="760"><br><img src="results/figures/fig5_closed_loop_failures.png" width="520"></p>

## Data
No external dataset is used. Every image is rendered by [Minigrid 3.2.0](https://minigrid.farama.org) (Farama Foundation) from fixed environment seeds, and every label comes from a BFS shortest-path computation on the true map (`src/gridnav.py`, checked by `src/test_labels.py`). `src/make_all_data.sh` regenerates all 19 splits in about a minute.

## Key settings
| Setting | Value |
|---|---|
| Tasks | SimpleCrossing S9N1, LavaCrossing S9N1, LavaCrossing S9N2 (+ S11N5 zero-shot) |
| Observation | egocentric k×k view (7×7 main; 5×5, 3×3 ablation), 8 px per tile, average-pooled to 28×28 RGB |
| History | 1 frame or 4 frames stacked on the channel axis |
| Training data | noisy-expert trajectories, ε = 0.25 (ε = 0.5 stress test) on 2000 training layouts |
| Model | 3 conv blocks (32/64/64, 3×3, max-pool) → FC 128 → 3 actions |
| Loss / optimizer | soft cross-entropy over the set of optimal actions; Adam, lr 1e-3, batch 256 |
| Stopping | at most 10 epochs, early stopping on validation accuracy (patience 2) |
| Seeds | 5 training seeds for main runs, 3 for ablations |
| Uncertainty | mean ± SD over seeds; 95% CI by bootstrapping test layouts (1000 resamples) |

## Repository
```
src/gridnav.py         BFS shortest-path labels, egocentric observations, noisy-expert trajectories
src/test_labels.py     unit tests of the labels (run first)
src/make_dataset.py    one dataset split -> data/*.npz
src/make_all_data.sh   all 19 splits used in the report
src/ceilings.py        ceilings + majority / lookup baselines -> results/ceil_*.json
src/models.py          CNN and symbolic CNN
src/train.py           one training run -> results/runs/*.json (+ .pt weights)
src/runner.py          the full experiment grid (restartable)
src/closed_loop.py     greedy rollouts of a trained model on unseen layouts
src/analysis.py        tables (results/RESULTS.md) and figures (results/figures/)
src/failure_cases.py   error decomposition and failure examples (results/failure_cases.json, fig4, fig5)
src/demo_utils.py      helpers for demo.ipynb
demo.ipynb             Colab demo
report/                final report, poster and a short demo video
results/runs/          every run: config, training history, per-frame test predictions; weights for the seed-0 main models
```

## Reproduce
```bash
pip install -r requirements.txt
cd src
python test_labels.py                 # label unit tests
bash make_all_data.sh                 # ~1 min: datasets in ../data
for a in "simple 7" "lava1 7" "lava2 7" "lava1 5" "lava1 3" "simple 7 test_eps05" "lava1 7 test_eps05" "lava2 7 test_eps05"; do python ceilings.py $a; done
python runner.py                      # ~2 h on 2 CPU cores (63 runs)
python closed_loop.py MiniGrid-LavaCrossingS9N1-v0 ../results/runs/main_lava1_k1_s0.json 100
python analysis.py                    # writes results/RESULTS.md and results/figures/
python failure_cases.py               # error decomposition and failure figures
```
To only recompute the tables and figures from the saved runs, run the `ceilings.py` loop (it needs the datasets) and `python analysis.py`.

**Seeds and splits:** the unit is the layout (environment seed): train 0–1999, validation 1,000,000–1,000,099, test 2,000,000–2,000,199, closed loop 3,000,000–3,000,099.

## Notes
- Frames are rendered at 8 px per tile and average-pooled to 28×28 before the CNN (a symbolic-input ablation shows no decision-relevant information is lost).
- Ceilings are estimated on the expert-trajectory distribution; where inputs are rare the estimate is optimistic, so coverage is reported and key comparisons are repeated on well-covered frames.
- References are listed in the report.

## Author and assistance
Individual project by Ibrohim Abrolov (230129, CS2-23), separate from the team project on reward shaping. Claude (Anthropic AI assistant) was used to write the code, run the experiments and draft the report, as stated in the report's assistance disclosure.
