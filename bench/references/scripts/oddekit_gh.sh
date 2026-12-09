export PIP_NO_CACHE_DIR=1 UV_NO_CACHE=1 PYTHONHASHSEED=0 PATH=$HOME/uplift/bin:$PATH
cd ~/uplift/repo && rm -rf ~/uplift/odde-venv && uv venv -q --seed --managed-python --python 3.11 ~/uplift/odde-venv && . ~/uplift/odde-venv/bin/activate
grep -v -E '^(#|opendde==|torch( |=|@)|nvidia-[a-z0-9-]+-cu12==|triton==)' opendde/environment/requirements.lock > ~/uplift/oddes.txt
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
pip install -q --no-deps -r ~/uplift/oddes.txt 2>&1 | tail -3
pip install -q --no-deps opendde/stock/opendde-1.1.1-py3-none-any.whl
python -c "import torch, cuequivariance_ops_torch as c; print('torch', torch.__version__, torch.cuda.is_available(), 'cueq', c.__version__)"
cd opendde && export OPENDDE_ROOT_DIR=$HOME/uplift/oddew; bash run.sh install 2>&1 | tail -2 | cut -c1-200
M="--use_msa false -s 101,102 -c 4 -p 200 -e 1"
for m in fast exact off; do rm -rf ~/uplift/oddeout/$m; bash run.sh pred --config h100 --mode $m -i ~/uplift/in512/odde_b512.json -o ~/uplift/oddeout/$m $M > ~/uplift/odde_$m.log 2>&1; echo "$m rc=$? $(grep -oE 'Model forward time: [0-9.]+' ~/uplift/odde_$m.log | tr '\n' ' ')"; grep -oE "KERNELS[^\n]{0,200}|STACK MISMATCH[^ ]*" ~/uplift/odde_$m.log | head -2; grep LEVER ~/uplift/odde_$m.log | grep -v state=on | grep -v not_in_mode | cut -c1-180 | head -6; done
