#!/bin/bash
# Full off device run inside the seeanything-dev container (8 CPUs, 12 GB):
#   desktop latency bench, PyTorch reference, sharded 1 thread workers per target, merge.
# usage (inside the container): bash /repo/toolkit/scripts/run_drift.sh N [SHARDS] [skipbench]
set -e
N=${1:-1000}
SH=${2:-8}
cd /work
if [ "$3" != "skipbench" ]; then
  python -m seeanything_export.bench --out /out/bench || echo "bench failed, continuing"
fi
if [ ! -f /work/drift/ref_$N.pkl ]; then
  python -m seeanything_export.drift ref --n $N
fi
# slow static INT8 shards first so they start early; then the rest interleaved by shard
JOBS=""
for s in $(seq 0 $((SH-1))); do JOBS="$JOBS ${SLOW_TARGET:-w8a16}:$s"; done
for s in $(seq 0 $((SH-1))); do for t in ${EXTRA_TARGETS:-fp32 fp16 int8dyn w8a8}; do JOBS="$JOBS $t:$s"; done; done
echo $JOBS | tr ' ' '\n' | xargs -P $SH -I{} sh -c '
  t=${1%%:*}; s=${1##*:}
  [ -f /work/drift/${t}_${s}of'$SH'.pkl ] && exit 0
  OMP_NUM_THREADS=1 python -m seeanything_export.drift worker --n '$N' --target $t --shard $s/'$SH' > /work/drift/log_${t}_${s}.txt 2>&1 || echo "FAILED $t $s"
' _ {}
python -m seeanything_export.drift merge --n $N --out ${OUT:-/out/drift} --targets ${MERGE_TARGETS:-fp32,fp16,int8dyn,w8a16,w8a8}
