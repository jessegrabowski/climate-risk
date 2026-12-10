#!/usr/bin/env bash
# Part 4/5 fits one after another, each under a 3 GB memory cap; skips finished fits (sample_or_load).
cd "$(dirname "$0")/../.." || exit 1
L=data/raw/coastal_surge/part4
for job in "a occ" "a size" "c occ" "c size"; do
  name=$(echo "$job" | tr ' ' '_')
  echo "start $job $(date +%T)" >> ${L}_queue.log
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 pixi run python experiments/coastal_surge/part4_fit.py $job > ${L}_${name}.log 2>&1
  echo "end $job exit $? $(date +%T)" >> ${L}_queue.log
done
echo "queue finished $(date +%T)" >> ${L}_queue.log
