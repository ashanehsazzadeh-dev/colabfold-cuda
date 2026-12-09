# boltz_fair.py: genuine Boltz-2 2.2.1 - two copies of a case in one process, each input's predict_step timed (the second
# is warm); 4 passes (recycling_steps 3), 200 steps, 1 sample, --no_kernels (cuequivariance is not installed)
import json, os, re, subprocess, sys, time, threading, pathlib, shutil
cases = json.load(open("cases.json")); only = sys.argv[1:] or list(cases)
def peak_watch(stop, out):
    while not stop.is_set():
        v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        out.append(int(v.split()[0])); time.sleep(0.2)
res = {}
for name in only:
    seq, a3m = cases[name]
    d = pathlib.Path(f"boltz/{name}").absolute(); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for i in range(2): (d / f"{name}_{i}.yaml").write_text(f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq}\n      msa: {a3m or 'empty'}\n")
    out = pathlib.Path(f"boltz/out-{name}").absolute(); shutil.rmtree(out, ignore_errors=True)
    stop = threading.Event(); mem = []; th = threading.Thread(target=peak_watch, args=(stop, mem)); th.start()
    p = subprocess.run([os.path.expanduser("~/venv_boltz/bin/python"), os.path.expanduser("~/h2h/boltz_run.py"), "predict", str(d),
                        "--out_dir", str(out), "--override", *([] if os.environ.get("BOLTZ_KERNELS") else ["--no_kernels"]), "--recycling_steps", "3", "--sampling_steps", "200",
                        "--diffusion_samples", "1", "--output_format", "pdb", "--num_workers", "0"], capture_output=True, text=True)
    stop.set(); th.join()
    ms = [float(x) for x in re.findall(r"H2H predict_step (\d+) ms", p.stdout + p.stderr)]
    if p.returncode or len(ms) < 2: print(name, "FAILED", (p.stdout + p.stderr)[-2000:]); continue
    res[name] = {"first_ms": round(ms[0]), "warm_ms": round(ms[1]), "gpu_peak_mib": max(mem)}
    print("boltz2 fair", name, res[name], flush=True)
json.dump(res, open("boltz_fair.json", "w"), indent=1)
