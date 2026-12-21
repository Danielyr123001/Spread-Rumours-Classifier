#!/usr/bin/env bash
# Run every experiment. Results go to results/ (about 15 hours on 2 CPU cores).
#   bash run_all.sh fast   skips the graph neural networks (about 6 hours)
set -euo pipefail
MODE="${1:-all}"
GC_RAW=data/upfd/gossipcop/raw
mkdir -p results
step() { echo; echo "== $*"; }

step tests
python tests/test_paper_pipeline.py

if [ ! -f data/weibo_timed/weibo_cascades.pkl ]; then
  step "weibo: keep only ids, parents and times"
  mkdir -p data/weibo_timed
  python weibo_extract.py data/weibo_raw data/weibo_timed/weibo_cascades.pkl
fi

step "datasets and confounds"
python confound_table.py

step "detection on unmodified data"
python fp_eval.py --dataset gossipcop --upfd_raw "$GC_RAW"
python fp_eval.py --dataset gossipcop
python fp_eval.py --dataset weibo --protocols random
python fp_eval.py --dataset weibo --window 2010-12-01,2014-04-30 --protocols chrono-0.7,random
python parts_overlap.py
python relative_time_audit.py

step "which class starts faster"
python burst_direction.py --dataset gossipcop
python burst_direction.py --dataset weibo
python burst_direction.py --dataset weibo --window 14944,16190 --out results/burst_direction_weibo_window.json

step "attacks on the feature-based detectors"
python redteam.py
python redteam.py --dataset weibo --window 2010-12-01,2014-04-30 --no_adaptive \
       --dets FP,GBT,GBT-advtrain,GBT-noburst,GBT-branch --out results/redteam_weibo_window.json

step "discrediting, retraining and the anomaly check"
python dilemma_stealth.py

if [ "$MODE" != "fast" ]; then
  step "attacks on graph neural networks"
  python gnn_redteam.py
  python gnn_redteam.py --archs HierCas,CasDacGCN --views whole,1h,first10 --draws 5 --seeds 0 \
         --aware_time_only --out results/redteam_gnn_cascade.json
  python onebot_1h.py
fi

