# ours_today.py <model ...>: ColabFold (CUDA) cf-af3 on the b512 case, as the page measures it - warm: the second fold of a
# two-line --batch in one process ("total N ms"); end to end: one fold in a fresh process, launch to saved file, run twice
# (the second is the number: every cache warm, as for the references). 4 passes, 200 steps, 1 sample, single sequence.
import json, os, re, subprocess, sys, time
C = os.path.expanduser("~/colabfold-cuda/cf-af3")
seq = json.load(open("cases.json"))["b512"][0]; os.makedirs("ours_today", exist_ok=True)
F0 = ["--steps=200", "--samples=1", "--accept-model-terms=alphafold3"]
# 4 trunk passes on every side. cf-af3's --recycles counts passes AFTER the first, except chai-1's, which counts TOTAL passes
# (chai-lab's num_trunk_recycles); and chai_fair.py runs chai-lab's two-call sampler, so chai-1 takes --chai-second-order.
FLAGS = {"chai1": ["--recycles=4", "--chai-second-order"]}
out = {}
for m in sys.argv[1:]:
    F = F0 + FLAGS.get(m, ["--recycles=3"])
    open("ours_today/b.batch", "w").write("".join(f"ours_today/{m}_{i}.pdb --sequence={seq}\n" for i in range(2)))
    p = subprocess.run([C, f"--model={m}", "--batch=ours_today/b.batch", *F], capture_output=True, text=True)
    folds = re.findall(r"total ([\d.]+) ms", p.stdout + p.stderr)
    e2e = []
    for k in range(2):
        t0 = time.time(); q = subprocess.run([C, f"--model={m}", f"--sequence={seq}", f"--out=ours_today/{m}_e2e.pdb", *F], capture_output=True, text=True); e2e.append(time.time() - t0)
        if q.returncode: e2e[-1] = None
    out[m] = {"warm_ms": round(float(folds[1])) if len(folds) > 1 else None, "e2e_s": [round(x, 2) if x else None for x in e2e], "rc": p.returncode}
    print("ours", m, out[m], flush=True)
json.dump(out, open(f"ours_today/ours-{os.uname().nodename}.json", "w"), indent=1)
