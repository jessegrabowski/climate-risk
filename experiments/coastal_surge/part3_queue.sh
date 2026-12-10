#!/usr/bin/env bash
# Runs the remaining Part 3 stages one after another (one fitted model in memory at a time); logs per stage.
cd "$(dirname "$0")/../.." || exit 1
L=data/raw/coastal_surge/part3
while ! grep -q "loo_gain_over_main" "${L}_counts_a.log" 2>/dev/null && pgrep -f "part3.py counts a" >/dev/null; do sleep 15; done
for stage in "counts b c" "placebo a b c" "forecast a b c" "damage a b c" "sens5 a b c"; do
  name=$(echo "$stage" | tr ' ' '_')
  echo "start $stage $(date +%T)" >> ${L}_queue.log
  pixi run python experiments/coastal_surge/part3.py $stage > "${L}_${name}.log" 2>&1
  echo "end $stage exit $? $(date +%T)" >> ${L}_queue.log
done
echo "queue finished $(date +%T)" >> ${L}_queue.log
