# of3mem.sh <python> <lengths...>: OpenFold3 inference at OpenFold3's settings with --cueq --ds, keeping each run's peak memory
PY=$1; shift; cd ~/h2h/of3len
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/openfold-3-v050 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUTLASS_PATH=$HOME/uplift/cutlass PATH=$(dirname $PY):$PATH
unset CUDA_HOME
for n in "$@"; do r=$(timeout 7200 $PY -W ignore bench_of3_infer_torch.py --tokens=$n --runs=3 --cueq --ds 2>&1 | grep -E "^run |^median|OutOfMemory" | tr '\n' ' ' | cut -c1-300); echo "mem $n: $r"; echo "$r" | grep -q median || break; done
echo OF3MEMDONE
