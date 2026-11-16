#!/usr/bin/env bash
# Timing of one FP8 switch, on against off, interleaved (on off on off) at each length: an unconditioned monomer,
# 60 steps, --fast, two designs a run (the second is the warm one; the last "sampling" line is reported).
#   bash rfd4p/bench/ab.sh [the off arm's flag, default --no-fp8] [lengths, default "128 256 512"]
# RFD4P_INT8 overrides the bundle (~/.cache/localfold/model-rfd4p-int8). See rfd4p/FP8-HANDOFF.md.
set -u
here="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$here"
sw="${1:---no-fp8}"; lens="${2:-128 256 512}"
int8="${RFD4P_INT8:-$HOME/.cache/localfold/model-rfd4p-int8}"; tmp="$(mktemp -d)"
for L in $lens; do
  echo "{\"contig\":\"a1:$L-${L}P\",\"nsteps\":60,\"recycleSchedule\":\"medium\"}" > "$tmp/job-$L.json"
  for arm in on off on off; do
    off=(); [ $arm = off ] && off=("$sw")
    ./cf-rfd4p --job="$tmp/job-$L.json" --int8="$int8" --out="$tmp/ab-$L-$arm.pdb" --fast --designs=2 ${off[@]+"${off[@]}"} > "$tmp/ab.log" 2>&1
    echo "L=$L $sw $arm rc=$? $(grep -oE "sampling [0-9.]+ s" "$tmp/ab.log" | tail -1)"
  done
done
rm -rf "$tmp"
