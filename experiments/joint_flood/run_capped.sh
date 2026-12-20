#!/bin/sh
# run_capped.sh GB LOG script args...  : pixi python under a memory cap, cores 0-7, peak memory written at the end
gb=$1; log=$2; shift 2
exec systemd-run --user --scope -q -p MemoryMax=${gb}G -p MemorySwapMax=0 taskset -c 0-7 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTENSOR_FLAGS=base_compiledir=/home/jan/work/scratch/pytensor_flood_2026-12-19 sh -c 'cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); pixi run python -u "$@"; s=$?; echo "peak_MB $(( $(cat $cg/memory.peak) / 1048576 ))"; exit $s' _ "$@" > "$log" 2>&1
