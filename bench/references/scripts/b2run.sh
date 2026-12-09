cd ~/uplift/repo/boltz2 && . ~/uplift/boltz2-venv/bin/activate && export BOLTZ_CACHE=$HOME/.boltz PYTHONHASHSEED=0
A="--recycling_steps 3 --sampling_steps 200 --diffusion_samples 1 --output_format pdb"
for m in fast exact; do rm -rf ~/uplift/b2out/$m
  bash run.sh pred --config a100 --mode $m --input ~/uplift/in512/b512.yaml --out_dir ~/uplift/b2out/$m --seeds 1,2 $A > ~/uplift/b2_$m.log 2>&1; echo "$m rc=$?"; grep -E "^PHASE item|ACTIVE" ~/uplift/b2_$m.log | cut -c1-200; done
# stock: two inputs in one process (off takes one path: a directory of two copies)
mkdir -p ~/uplift/in512/two && cp ~/uplift/in512/b512.yaml ~/uplift/in512/two/b512_0.yaml && cp ~/uplift/in512/b512.yaml ~/uplift/in512/two/b512_1.yaml
rm -rf ~/uplift/b2out/off; bash run.sh pred --config a100 --mode off --input ~/uplift/in512/two --out_dir ~/uplift/b2out/off $A > ~/uplift/b2_off.log 2>&1; echo "off rc=$?"; grep -E "^PHASE item" ~/uplift/b2_off.log | cut -c1-200
