export PATH=$HOME/uplift/bin:$HOME/.local/bin:$PATH PIP_NO_CACHE_DIR=1 UV_NO_CACHE=1 PYTHONHASHSEED=0 CFLAGS=-g0
mkdir -p ~/uplift/rf3w; [ -f ~/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt ] && ln -sf ~/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt ~/uplift/rf3w/
cd ~/uplift/repo && uv venv -q --seed --managed-python --python 3.12.1 ~/uplift/rf3kit-venv && . ~/uplift/rf3kit-venv/bin/activate
grep -v '^#' rosettafold3/environment/requirements.lock > ~/uplift/rf3s.txt && python -m pip install -q --no-deps -r ~/uplift/rf3s.txt 2>&1 | tail -4
python -m pip install -q --no-deps --force-reinstall nvidia-cudnn-cu13==9.20.0.48 nvidia-nccl-cu13==2.29.7 2>&1 | tail -2
cd rosettafold3 && bash run.sh install --make-venv --weights ~/uplift/rf3w 2>&1 | tail -3 | cut -c1-220
export ROSETTAFOLD3_OPT_STOCK_PYTHON="$(command -v python)" ROSETTAFOLD3_OPT_CKPT=$HOME/uplift/rf3w/rf3_foundry_01_24_latest_remapped.ckpt
bash run.sh check --config ${CFG:-a100} --mode fast 2>&1 | tail -3 | cut -c1-260
