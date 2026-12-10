#!/usr/bin/env bash
# After the first Part 4 queue: scenario tables (memory-lean thin()), then the Part 5 runs; 3 GB cap each.
cd "$(dirname "$0")/../.." || exit 1
L=data/raw/coastal_surge/part45
while ! grep -q "queue finished" data/raw/coastal_surge/part4_run_queue.log; do sleep 10; done
for job in "part4_run.py a tables" "part4_run.py base tables" "part5_run.py noslr curves" "part5_run.py slr curves" "part5_run.py high curves" "part5_run.py noslr tables" "part5_run.py slr tables"; do
  name=$(echo "$job" | tr ' .' '__')
  echo "start $job $(date +%T)" >> ${L}_queue.log
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 pixi run python experiments/coastal_surge/$job > ${L}_${name}.log 2>&1
  echo "end $job exit $? $(date +%T)" >> ${L}_queue.log
done
echo "queue finished $(date +%T)" >> ${L}_queue.log
