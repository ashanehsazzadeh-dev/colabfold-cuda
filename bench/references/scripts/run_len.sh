# run_len.sh <python> <lengths...>: OpenFold3's own inference at OpenFold3's settings (1,024 alignment rows, 1+3 cycles, 5 samples x 200
# steps, confidence heads, bf16) through bench_of3_infer_torch.py, with its own cuEquivariance triangle kernels (--cueq) and with
# cuEquivariance + DeepSpeed (--cueq --ds); median of the warm runs; stops at the first out-of-memory.
PY=$1; shift; cd ~/h2h/of3len
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/openfold-3-v050 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUTLASS_PATH=$HOME/uplift/cutlass PATH=$(dirname $PY):$PATH
for arm in "--cueq" "--cueq --ds"; do for n in "$@"; do
  r=$(timeout 7200 $PY -W ignore bench_of3_infer_torch.py --tokens=$n --runs=3 $arm 2>&1 | grep -E "^median|OutOfMemory|triton triangle|Error" | tr '\n' ' ' | cut -c1-260)
  echo "len $n [$arm]: $r"; echo "$r" | grep -q "^.*median" || break
done; done
