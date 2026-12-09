echo "### chai1"; CFG=h100 bash ~/uplift/c1run_noff.sh 2>&1 | grep -vE "termcap|dumb"
echo "### boltz2"; cd ~/uplift/repo/boltz2 && . ~/uplift/boltz2-venv/bin/activate && export BOLTZ_CACHE=$HOME/.boltz PYTHONHASHSEED=0
A="--recycling_steps 3 --sampling_steps 200 --diffusion_samples 1 --output_format pdb"
for m in fast exact; do rm -rf ~/uplift/b2out/$m; bash run.sh pred --config h100 --mode $m --input ~/uplift/in512/b512.yaml --out_dir ~/uplift/b2out/$m --seeds 1,2 $A > ~/uplift/b2_$m.log 2>&1; echo "$m rc=$?"; grep -E "^PHASE item" ~/uplift/b2_$m.log | cut -c1-160; done
echo "### refusals"; cd ~/uplift; grep -hoiE "not_landed[^ ]*|cannot open shared object[^ ]*|refused[^)]{0,120}|no_prebuilt[^ ]*|Unavailable[^)]{0,120}|stepped_aside:[^ ]*|state=(skipped|off|failed) reason=[^ ]*" c1_fast.log c1_exact.log b2_fast.log b2_exact.log | sort | uniq -c | sort -rn | head -20
