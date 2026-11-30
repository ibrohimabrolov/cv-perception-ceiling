# Results

Accuracy = share of test frames where the predicted action is in the BFS-optimal set. Format: mean ± SD over seeds [95% layout-bootstrap CI] (n seeds). Ceilings are exact upper bounds for the given input length.

## Table 1 — Main comparison (7×7 view, ε = 0.25, 200 unseen layouts)

| Task | Majority | Lookup (1 frame) | Linear (1 frame) | CNN 1 frame | **Ceiling 1 frame** | gap to ceiling (pp) | CNN 4 frames | Ceiling 4 frames (coverage) |
|---|---|---|---|---|---|---|---|---|
| SimpleCrossing S9N1 | 71.5 | 93.7 | 89.1 ± 0.0 [88.0, 90.3] (n=1) | 93.4 ± 0.4 [92.5, 94.2] (n=5) | **94.4** | 1.0 | 96.3 ± 0.2 [95.5, 97.0] (n=5) | 98.9 (62%) |
| LavaCrossing S9N1 | 72.7 | 94.3 | 90.5 ± 0.0 [89.3, 91.6] (n=1) | 94.2 ± 0.3 [93.3, 95.1] (n=5) | **94.9** | 0.7 | 96.8 ± 0.4 [96.0, 97.5] (n=5) | 98.9 (65%) |
| LavaCrossing S9N2 | 68.5 | 92.4 | 87.9 ± 0.0 [86.5, 89.2] (n=1) | 93.1 ± 1.2 [92.2, 94.0] (n=5) | **96.1** | 2.9 | 95.9 ± 0.4 [95.0, 96.7] (n=5) | 99.5 (35%) |

## H2 — Does a 4-frame history exceed the single-frame ceiling?

| Task / test | CNN 4 frames | Ceiling 1 frame | difference (pp) | CI of CNN-4 above ceiling? |
|---|---|---|---|---|
| SimpleCrossing S9N1, ε = 0.25 | 96.3 ± 0.2 [95.5, 97.0] (n=5) | 94.4 | +1.9 | yes |
| SimpleCrossing S9N1, ε = 0.5 (stress) | 92.4 ± 0.5 [91.4, 93.4] (n=5) | 89.2 | +3.2 | yes |
| LavaCrossing S9N1, ε = 0.25 | 96.8 ± 0.4 [96.0, 97.5] (n=5) | 94.9 | +1.9 | yes |
| LavaCrossing S9N1, ε = 0.5 (stress) | 91.9 ± 0.9 [90.8, 92.9] (n=5) | 89.9 | +1.9 | yes |
| LavaCrossing S9N2, ε = 0.25 | 95.9 ± 0.4 [95.0, 96.8] (n=5) | 96.1 | -0.1 | no |
| LavaCrossing S9N2, ε = 0.5 (stress) | 91.9 ± 0.7 [90.8, 93.0] (n=5) | 93.6 | -1.7 | no |

## Covered-subset check (frames whose 1-frame input occurs ≥ 5 times in train+test)

| Task / test | covered share | Ceiling 1 frame (covered) | CNN 1 frame (covered) | gap (pp) | CNN 4 frames (covered) | 4-frame minus ceiling (pp) |
|---|---|---|---|---|---|---|
| SimpleCrossing S9N1, ε = 0.25 | 97% | 94.3 | 93.7 | 0.5 | 96.6 | +2.3 |
| SimpleCrossing S9N1, ε = 0.5 | 96% | 88.9 | 87.2 | 1.7 | 92.6 | +3.7 |
| LavaCrossing S9N1, ε = 0.25 | 98% | 94.8 | 94.4 | 0.5 | 96.9 | +2.1 |
| LavaCrossing S9N1, ε = 0.5 | 95% | 89.7 | 87.9 | 1.8 | 92.4 | +2.7 |
| LavaCrossing S9N2, ε = 0.25 | 85% | 95.8 | 94.5 | 1.4 | 96.6 | +0.8 |
| LavaCrossing S9N2, ε = 0.5 | 83% | 92.9 | 90.3 | 2.6 | 92.9 | +0.0 |

## Table 2 — View size (LavaCrossing S9N1)

| View | Ceiling 1 frame | CNN 1 frame | gap (pp) | CNN 4 frames | gain of history (pp) |
|---|---|---|---|---|---|
| 7×7 | 94.9 | 94.2 ± 0.3 [93.3, 95.0] (n=5) | 0.7 | 96.8 ± 0.4 [96.0, 97.4] (n=5) | +2.6 |
| 5×5 | 90.0 | 89.2 ± 0.4 [88.2, 90.3] (n=3) | 0.7 | 94.1 ± 0.4 [93.3, 94.8] (n=3) | +4.8 |
| 3×3 | 86.8 | 86.2 ± 0.4 [85.1, 87.3] (n=3) | 0.7 | 89.4 ± 0.3 [88.3, 90.6] (n=3) | +3.3 |

## Table 3 — Other ablations (LavaCrossing S9N1, 7×7)

| Setting | Accuracy |
|---|---|
| CNN, 1 frame, 2000 layouts (main) | 94.2 ± 0.3 [93.3, 95.0] (n=5) |
| CNN, 2 frames | 96.6 ± 0.1 [95.9, 97.3] (n=3) |
| CNN, 4 frames | 96.8 ± 0.4 [96.0, 97.5] (n=5) |
| Symbolic input (one-hot grid), 1 frame | 94.2 ± 0.3 [93.4, 95.1] (n=3) |
| CNN, 1 frame, 100 layouts (same epochs as main) | 72.7 ± 0.0 [71.5, 74.1] (n=3) |
| CNN, 1 frame, 100 layouts (≈ same gradient steps, patience 10) | 92.9 ± 0.0 [91.8, 94.0] (n=3) |
| CNN, 1 frame, 500 layouts (same epochs) | 93.1 ± 0.7 [92.2, 94.1] (n=3) |
| CNN, 1 frame, 500 layouts (≈ same gradient steps, patience 10) | 94.0 ± 0.2 [93.1, 95.0] (n=3) |

## Table 4 — Zero-shot to the larger maze (trained on LavaCrossing S9N1 + S9N2)

| Model | S9N1 test | S9N2 test | **S11N5 (unseen size)** |
|---|---|---|---|
| CNN 1 frame | 94.4 ± 0.1 [93.5, 95.3] (n=3) | 94.6 ± 0.3 [93.8, 95.4] (n=3) | 91.6 ± 0.5 [90.9, 92.4] (n=3) |
| CNN 4 frames | 97.4 ± 0.4 [96.7, 98.0] (n=3) | 96.6 ± 0.4 [95.7, 97.4] (n=3) | 95.1 ± 0.6 [94.5, 95.7] (n=3) |

## Table 5 — Closed loop (greedy policy, 100 unseen layouts per task)

| Task | Model | Success | Lava death | Timeout | SPL |
|---|---|---|---|---|---|
| SimpleCrossing S9N1 | CNN 1 frame(s) | 92.6 ± 2.7 | 0.0 | 7.4 | 0.905 |
| SimpleCrossing S9N1 | CNN 4 frame(s) | 95.8 ± 3.8 | 0.0 | 4.2 | 0.925 |
| LavaCrossing S9N1 | CNN 1 frame(s) | 88.6 ± 5.1 | 9.6 | 1.8 | 0.882 |
| LavaCrossing S9N1 | CNN 4 frame(s) | 89.6 ± 6.7 | 9.2 | 1.2 | 0.878 |
| LavaCrossing S9N2 | CNN 1 frame(s) | 88.2 ± 6.1 | 0.0 | 11.8 | 0.871 |
| LavaCrossing S9N2 | CNN 4 frame(s) | 98.2 ± 1.3 | 0.4 | 1.4 | 0.965 |
