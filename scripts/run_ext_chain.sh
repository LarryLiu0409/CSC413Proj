#!/bin/bash
# Full extension chain (resumable: finished runs are skipped).
cd "$(dirname "$0")/.."
T=scripts/train.py; L=results/sweep_ext.log
for e in ret rv5 dist; do
  python $T --sweep grid --target $e --workers 6 && python $T --sweep final --target $e --workers 6 && python $T --sweep collect --target $e || { echo FAIL $e >> $L; exit 1; }
done >> $L 2>&1
python $T --sweep grid --target wf --workers 6 >> $L 2>&1 && python $T --sweep collect --target wf >> $L 2>&1
python scripts/stability.py --target ret >> $L 2>&1
python scripts/stability.py --target rv5 >> $L 2>&1
echo CHAIN_DONE > results/ext_chain.done
