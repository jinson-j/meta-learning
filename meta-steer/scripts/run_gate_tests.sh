#!/bin/bash
# Runs C2 then C1 as two parallel shards each (1 torch thread per process).
cd "$(dirname "$0")/.."
for s in 0 1; do MS_THREADS=1 python3 scripts/12_warmstart.py $s 2 > out/warmstart_$s.log 2>&1 & done; wait
for s in 0 1; do MS_THREADS=1 python3 scripts/11_premise_rl.py $s 2 > out/premise_$s.log 2>&1 & done; wait
echo done > out/gate_tests.done
