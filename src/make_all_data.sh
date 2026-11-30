#!/usr/bin/env bash
# Regenerate every dataset split used in the report (about 1 minute on 2 CPU cores).
# Seeds: train 0-1999, validation 1,000,000-1,000,099, test 2,000,000-2,000,199.
set -e
D=../data
cat <<JOBS | xargs -P 2 -L 1 python3 make_dataset.py
MiniGrid-SimpleCrossingS9N1-v0 7 0 2000 0.25 $D/simple_v7_train.npz
MiniGrid-SimpleCrossingS9N1-v0 7 1000000 100 0.25 $D/simple_v7_val.npz
MiniGrid-SimpleCrossingS9N1-v0 7 2000000 200 0.25 $D/simple_v7_test.npz
MiniGrid-SimpleCrossingS9N1-v0 7 2000000 200 0.5 $D/simple_v7_test_eps05.npz
MiniGrid-LavaCrossingS9N1-v0 7 0 2000 0.25 $D/lava1_v7_train.npz
MiniGrid-LavaCrossingS9N1-v0 7 1000000 100 0.25 $D/lava1_v7_val.npz
MiniGrid-LavaCrossingS9N1-v0 7 2000000 200 0.25 $D/lava1_v7_test.npz
MiniGrid-LavaCrossingS9N1-v0 7 2000000 200 0.5 $D/lava1_v7_test_eps05.npz
MiniGrid-LavaCrossingS9N2-v0 7 0 2000 0.25 $D/lava2_v7_train.npz
MiniGrid-LavaCrossingS9N2-v0 7 1000000 100 0.25 $D/lava2_v7_val.npz
MiniGrid-LavaCrossingS9N2-v0 7 2000000 200 0.25 $D/lava2_v7_test.npz
MiniGrid-LavaCrossingS9N2-v0 7 2000000 200 0.5 $D/lava2_v7_test_eps05.npz
MiniGrid-LavaCrossingS9N1-v0 5 0 2000 0.25 $D/lava1_v5_train.npz
MiniGrid-LavaCrossingS9N1-v0 5 1000000 100 0.25 $D/lava1_v5_val.npz
MiniGrid-LavaCrossingS9N1-v0 5 2000000 200 0.25 $D/lava1_v5_test.npz
MiniGrid-LavaCrossingS9N1-v0 3 0 2000 0.25 $D/lava1_v3_train.npz
MiniGrid-LavaCrossingS9N1-v0 3 1000000 100 0.25 $D/lava1_v3_val.npz
MiniGrid-LavaCrossingS9N1-v0 3 2000000 200 0.25 $D/lava1_v3_test.npz
MiniGrid-LavaCrossingS11N5-v0 7 2000000 200 0.25 $D/lava5_s11_v7_test.npz
JOBS
