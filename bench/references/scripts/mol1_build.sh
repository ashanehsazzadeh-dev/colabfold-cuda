export PATH=$HOME/uplift/bin:$HOME/.local/bin:$PATH UV_NO_CACHE=1 PIP_NO_CACHE_DIR=1
M=$HOME/mol1/Mol-1; [ -d $M ] || { mkdir -p ~/mol1 && git clone -q https://github.com/$(git -C ~/mol1/Mol-1 remote get-url origin 2>/dev/null | sed 's#.*github.com/##') $M; }
uv venv -q --seed --managed-python --python 3.12 ~/uplift/mol1-venv && . ~/uplift/mol1-venv/bin/activate
pip install -q torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -2
pip install -q -r $M/requirements.txt 2>&1 | tail -3
pip install -q --no-deps -e $M 2>&1 | tail -2
pip install -q ninja setuptools 2>&1 | tail -1
python -c "import torch, cuequivariance_ops_torch as c, opt_core; print('torch', torch.__version__, 'cueq', c.__version__, 'opt_core', getattr(opt_core,'__version__','?'))"
cd $M && MOL_ROOT_DIR=$HOME python -c "from mol.runner.batch_inference import mol_cli; mol_cli()" doctor 2>&1 | grep -iE "triangle|kernel|auto|layernorm|opt_core|cuequi" | head -10
