export CUDA_HOME=$HOME/uplift/cuda13 PATH=$HOME/uplift/cuda13/bin:$PATH CUTLASS_INC=$HOME/uplift/cutlass42/x/cutlass_library/source/include TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=32
OC=$HOME/uplift/repo/common/opt_core; K=$OC/opt_core/kernels
ls -la $K/transition/flash_sm90a/prebuilt/ | head; 
for v in chai1 boltz2; do
  . ~/uplift/$v-venv/bin/activate; export LD_LIBRARY_PATH=$(python -c 'import site;print(site.getsitepackages()[0])')/nvidia/cu13/lib:$CUDA_HOME/lib64
  key=$(python - <<'P'
import torch; print("torch%s-cu%s" % (torch.__version__.split("+")[0], torch.version.cuda.replace(".", "")))
P
)
  echo "##### $v $key"
  ( cd $K/transition/flash_sm90a/csrc && python build.py --out ../prebuilt/$key > ~/uplift/arm3_${v}_flash.log 2>&1 ); echo "flash_sm90a rc=$?: $(tail -2 ~/uplift/arm3_${v}_flash.log | tr '\n' ' ' | cut -c1-200)"
  mkdir -p /tmp/ditb; ( cd /tmp && PYTHONPATH=$HOME/uplift/shim python $K/apb/dit_exact/build_prebuilt.py --build-dir /tmp/ditb > ~/uplift/arm3_${v}_dit.log 2>&1 ); echo "dit_exact rc=$?: $(tail -1 ~/uplift/arm3_${v}_dit.log | cut -c1-200)"; rm -rf /tmp/ditb
  deactivate
done
. ~/uplift/chai1-venv/bin/activate; cd $OC && python tools/binary_sums.py --write | tail -4 && python tools/binary_sums.py | tail -1
