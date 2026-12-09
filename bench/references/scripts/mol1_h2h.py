# mol1_h2h.py: Mol-1 (~/mol1/Mol-1 bfc01fa, mol-1-base.pt), seeds 101,102 - the second "Model forward time" is warm; 4 cycles, 200 steps, 1 sample, bf16, LAYERNORM_TYPE=torch
# "Model forward time" is the warm fold; 4 passes (N_cycle 4), 200 steps, 1 sample, bf16
import json, os, re, subprocess, sys, time, threading, pathlib, shutil
cases = json.load(open("cases.json")); only = sys.argv[1:] or list(cases)
def peak_watch(stop, out):
    while not stop.is_set():
        v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        out.append(int(v.split()[0])); time.sleep(0.2)
H = os.path.expanduser("~"); res = {}
for name in only:
    seq, a3m = cases[name]
    chain = {"sequence": seq, "count": 1}
    if a3m: chain["unpairedMsaPath"] = a3m; chain["pairedMsaPath"] = ""
    jp = pathlib.Path(f"mol1/{name}.json").absolute(); jp.parent.mkdir(exist_ok=True)
    jp.write_text(json.dumps([{"name": name, "sequences": [{"proteinChain": chain}]}]))
    out = pathlib.Path(f"mol1/out-{name}").absolute(); shutil.rmtree(out, ignore_errors=True)
    stop = threading.Event(); mem = []; th = threading.Thread(target=peak_watch, args=(stop, mem)); th.start()
    t0 = time.time()
    p = subprocess.run([f"{H}/venv_protenix/bin/python", "-c", "from mol.runner.batch_inference import mol_cli; mol_cli()", "pred",
                        "-i", str(jp), "-o", str(out), "--load_checkpoint_path", f"{H}/mol1_weights/mol-1-base.pt",
                        "--use_msa", "true" if a3m else "false", "-s", "101,102", "-c", "4",
                        "-p", "200", "-e", "1", "-d", "bf16"],
                       cwd=f"{H}/mol1/Mol-1", capture_output=True, text=True, env={**os.environ, "PYTHONPATH": f"{H}/mol1/Mol-1:{H}/h2h/pydeps-ptx", "MOL_ROOT_DIR": H, "LAYERNORM_TYPE": "torch"})
    t = time.time() - t0; stop.set(); th.join()
    log = p.stdout + p.stderr
    fw = [float(x) for x in re.findall(r"Model forward time:\s*([\d.]+)", log)]
    if p.returncode or len(fw) < 2: print(name, "FAILED rc", p.returncode, log[-3000:]); continue
    res[name] = {"process_s": round(t, 1), "first_ms": round(fw[0] * 1000), "warm_ms": round(fw[1] * 1000), "gpu_peak_mib": max(mem)}
    print("mol1 ref", name, res[name], flush=True)
json.dump(res, open("mol1.json", "w"), indent=1)
