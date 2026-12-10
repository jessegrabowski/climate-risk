#!/usr/bin/env bash
# Landlocked-shift investigation: term a without the has_lecz indicator on the damage side (size and chance refits, then tables).
cd "$(dirname "$0")/../.." || exit 1
L=data/raw/coastal_surge/part6
for job in "part4_fit.py p occ" "part4_fit.py p size" "part4_run.py p tables"; do
  echo "start $job $(date +%T)" >> ${L}_queue.log
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 pixi run python experiments/coastal_surge/$job > ${L}_$(echo $job | tr ' .' '__').log 2>&1
  echo "end $job exit $? $(date +%T)" >> ${L}_queue.log
done
echo "queue finished $(date +%T)" >> ${L}_queue.log
