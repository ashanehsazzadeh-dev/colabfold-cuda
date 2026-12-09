CFG=${CFG:-a100}; cd ~/uplift/repo/chai1 && . ~/uplift/chai1-venv/bin/activate && export CHAI_DOWNLOADS_DIR=$HOME/chai1_weights CUDA_HOME=$HOME/uplift/cuda-13.0 PYTHONHASHSEED=0
A="--num-trunk-recycles 4 --num-diffn-timesteps 200 --num-diffn-samples 1"
OFF="alloc,confmemo,exactln,hoist2,msa_chunk,nograph,prefetch,rankcc,tailasync,templ_empty,transition,msa_pad"
for D in 8 16384; do rm -rf ~/uplift/c1out/d$D
  PYTHONPATH=$HOME/uplift/c1depth CHAI_MSA_DEPTH=$D MODEL_OPT_LEVERS_OFF=$OFF bash run.sh pred --config $CFG --mode exact --input ~/uplift/in512/chai_items.json --out_dir ~/uplift/c1out --tag d$D $A > ~/uplift/c1_d$D.log 2>&1
  echo "## depth $D rc=$?"; grep -E "c1depth|FORWARD item|Error" ~/uplift/c1_d$D.log | sort -u | cut -c1-200
done
