#!/usr/bin/env bash
cd "$(dirname "$0")/../.." || exit 1
L=data/raw/coastal_surge/part5
for job in "noslr curves" "slr curves" "high curves" "noslr tables" "slr tables"; do
  name=$(echo "$job" | tr ' ' '_')
  echo "start $job $(date +%T)" >> ${L}_queue.log
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 pixi run python experiments/coastal_surge/part5_run.py $job > ${L}_${name}.log 2>&1
  echo "end $job exit $? $(date +%T)" >> ${L}_queue.log
done
echo "queue finished $(date +%T)" >> ${L}_queue.log
