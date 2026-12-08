#!/usr/bin/env bash
# Rebuild every number of the paper. Run from this folder. About 15 minutes on a laptop.
set -e
for s in experiments check_contour check_floor sufficiency check_sufficiency strongest composite check_composite theorem_check theorem_check2 theorem_check3; do
  echo "== $s"; python3 $s.py
done
python3 make_figure1.py Figure1_trace.pdf
