#!/usr/bin/env bash
# Waits for the base curve run, then the remaining Part 4 runs one after another under a 3 GB cap.
cd "$(dirname "$0")/../.." || exit 1
L=data/raw/coastal_surge/part4_run
while pgrep -f "part4_run.py base curves" > /dev/null; do sleep 10; done
for job in "a curves" "a tables" "base tables" "c curves"; do
  name=$(echo "$job" | tr ' ' '_')
  echo "start $job $(date +%T)" >> ${L}_queue.log
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 pixi run python experiments/coastal_surge/part4_run.py $job > ${L}_${name}.log 2>&1
  echo "end $job exit $? $(date +%T)" >> ${L}_queue.log
done
echo "queue finished $(date +%T)" >> ${L}_queue.log
