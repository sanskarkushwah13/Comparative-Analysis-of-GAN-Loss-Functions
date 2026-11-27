#!/bin/bash
# Downstream test for every finished main-protocol run (default hybrid_a0.5 and all baselines).
PRIMARY=${1:-n5}
for d in results/$PRIMARY/*/*/seed*; do
  [ -f "$d/G_final.pt" ] || continue
  [ -f "$d/downstream.json" ] && continue
  case "$d" in *hybrid_a0.5*|*/std/*|*/lsgan/*|*/wgan/*|*/wgangp/*|*/hinge/*|*/hinge_gp/*) ;; *) continue;; esac
  extra=""
  case "$d" in */chexpert/*) extra="--chexpert_root ${CHEXPERT_ROOT:?set CHEXPERT_ROOT}";; esac
  python downstream.py --run_dir "$d" $extra
done
