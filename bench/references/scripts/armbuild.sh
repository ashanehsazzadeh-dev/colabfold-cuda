export CUDA_HOME=$HOME/uplift/cuda13 PATH=$HOME/uplift/cuda13/bin:$PATH CUTLASS_INC=$HOME/uplift/cutlass42/x/cutlass_library/source/include TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=32
K=$HOME/uplift/repo/common/opt_core/opt_core/kernels
for v in chai1 boltz2; do
  . ~/uplift/$v-venv/bin/activate; python -m pip install -q ninja; export LD_LIBRARY_PATH=$(python -c 'import site;print(site.getsitepackages()[0])')/nvidia/cu13/lib:$CUDA_HOME/lib64
  echo "##### $v: $(python -c 'import torch,sys;print(torch.__version__, sys.version.split()[0])')"
  for b in transition/build_flash_prebuilt.py triattn/cuda_sm90a/build_prebuilt.py trimul/tx_sm90a/build_prebuilt.py apb/dit_exact/build_prebuilt.py triattn/triattn_native/build_prebuilt.py; do
    ( cd $K/$(dirname $b) && timeout 3600 python $(basename $b) > ~/uplift/armbuild_${v}_$(echo $b | tr / _).log 2>&1 ); echo "$b rc=$?: $(tail -1 ~/uplift/armbuild_${v}_$(echo $b | tr / _).log | cut -c1-180)"
  done
  ( cd $K/../.. && timeout 3600 python -m opt_core.kernels.ln.exactln.build_prebuilt --archs 90,80 > ~/uplift/armbuild_${v}_exactln.log 2>&1 ); echo "exactln rc=$?: $(tail -1 ~/uplift/armbuild_${v}_exactln.log | cut -c1-180)"
  deactivate
done
