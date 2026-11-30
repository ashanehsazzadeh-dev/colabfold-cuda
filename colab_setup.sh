#!/usr/bin/env bash
# Set up cf-af3, cf-af2 and cf-ef2 on a fresh machine (a Colab VM: T4, L4 or A100): build them for this GPU, then
# download their weights into ~/.cache/localfold.
#
#   bash colab_setup.sh [--accept-model-terms=alphafold3] [ef2] [af3] [af2]    (all three when none is named)
#
# AlphaFold 3's weights need DeepMind's terms accepted: pass --accept-model-terms=alphafold3, or the script stops at
# that download (after building everything and fetching the others). Running it again fetches nothing twice.
set -euo pipefail
repo="$(cd "$(dirname "$0")" && pwd)"
terms=(); ports=()
for a in "$@"; do
  case "$a" in --accept-model-terms=*) terms=("$a") ;; *) ports+=("$a") ;; esac
done
[ ${#ports[@]} -gt 0 ] || ports=(ef2 af3 af2)
echo "GPU: $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -1)"

for port in "${ports[@]}"; do
  case "$port" in ef2|af3|af2) ;; *) echo "unknown port $port (ef2, af3, af2)" >&2; exit 1 ;; esac
done
# built FIRST, and AF3's weights fetched LAST: its download asks for DeepMind's terms and refuses without them, which
# must not leave the other ports unbuilt or unfetched
bash "$repo/build.sh" "${ports[@]}"       # (the featurisers too: the fetcher is one of their names)
fetch="$repo/cpp/featurise/fetch-weights"
for port in "${ports[@]}"; do
  case "$port" in
    ef2) "$fetch" ef2-fast-600m ;;                        # (read as they are: no export)
    af2) "$fetch" model_1_ptm model_1_multimer_v3 ;;      # (read through its weight walk)
  esac
done
for port in "${ports[@]}"; do [ "$port" != af3 ] || "$fetch" ${terms[@]+"${terms[@]}"} af3; done      # (read through its weight walk)
echo "ready: ${ports[*]}"
