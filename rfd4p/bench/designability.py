"""Designability of cf-rfd4p's designs, FP8 pair transition on against off: each arm generates N designs a length (one
process, --designs=N, the same seeds), every design's own sequence is refolded by a resident cf-ef2 (ESMFold2-Fast on
ESM-C 6B, 200 scheduled steps), and the design is scored against its refold - CA RMSD after superposition (scRMSD),
designable at < 2 A - with the refold's pLDDT.

    python3 rfd4p/bench/designability.py <out dir> <L:N,L:N,...> [seed]

The arms: ARMVAR names the switch the "off" arm sets to 0 (default LOCALFOLD_RFD4_FP8, the pair transition;
LOCALFOLD_RFD4_TRI_FP8 for the triangle projections). Bundles, each overridable by environment variable:
RFD4P_INT8 (~/.cache/localfold/model-rfd4p-int8), EF2_TRUNK (~/.cache/localfold/af3am-esmfold2_fast), EF2_TOWER
(~/.cache/localfold/af3am-esmc) - af3-any-model's blobs, which `cpp/featurise/fetch-weights ef2-fast` fetches. Needs numpy, and cf-rfd4p and cf-ef2 built (bash build.sh rfd4p ef2).
Written on the DGX Spark (2026-11-13); see rfd4p/FP8-HANDOFF.md.
"""
import glob, os, re, subprocess, sys, time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = sys.argv[1]
SPEC = [tuple(int(v) for v in x.split(":")) for x in sys.argv[2].split(",")]
SEED = [f"--seed={sys.argv[3]}"] if len(sys.argv) > 3 else []
THREE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
             MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
CACHE = os.path.expanduser("~/.cache/localfold")
TRUNK = os.environ.get("EF2_TRUNK", os.path.join(CACHE, "af3am-esmfold2_fast"))
TOWER = os.environ.get("EF2_TOWER", os.path.join(CACHE, "af3am-esmc"))
INT8 = os.environ.get("RFD4P_INT8", os.path.join(CACHE, "model-rfd4p-int8"))


def cas(path):
    seq, xyz, bf = [], [], []
    for l in open(path):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            seq.append(THREE.get(l[17:20], "X")); xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            bf.append(float(l[60:66]))
    return "".join(seq), np.array(xyz), np.array(bf)


def rmsd(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return float(np.sqrt(max(0.0, ((a * a).sum() + (b * b).sum() - 2 * s.sum()) / len(a))))


os.makedirs(OUT, exist_ok=True)
designs = []      # (arm, L, path)
ARMVAR = os.environ.get("ARMVAR", "LOCALFOLD_RFD4_FP8")     # (the switch the off arm turns off)
for arm, env in (("off", {ARMVAR: "0"}), ("on", {})):
    for L, N in SPEC:
        job = os.path.join(OUT, f"job-{L}.json")
        open(job, "w").write('{"contig":"a1:%d-%dP","nsteps":60,"recycleSchedule":"medium"}' % (L, L))
        base = os.path.join(OUT, f"{arm}-{L}.pdb")
        t = time.time()
        p = subprocess.run([os.path.join(REPO, "cf-rfd4p"), f"--job={job}", "--int8=" + INT8,
                            f"--out={base}", "--fast", f"--designs={N}"] + SEED, cwd=REPO, env=dict(os.environ, **env), capture_output=True, text=True)
        if p.returncode: sys.exit(p.stdout[-800:] + p.stderr[-800:])
        files = [base] + [base[:-4] + f"_{k}.pdb" for k in range(2, N + 1)]
        print(f"{arm} L={L}: {N} designs in {time.time() - t:.0f} s", flush=True)
        designs += [(arm, L, f) for f in files]

# refold every design's sequence on one resident cf-ef2
root = os.path.join(OUT, "ef2"); subprocess.run(["rm", "-rf", root]); jobs = os.path.join(root, "jobs"); os.makedirs(jobs)
for i, (_, _, f) in enumerate(designs):
    seq = cas(f)[0]
    p = subprocess.run([os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), f"{root}/d{i}", f"--fold-bundle={TRUNK}",
                        f"--sequence={seq}"], cwd=REPO, capture_output=True, text=True)
    if p.returncode: sys.exit(p.stderr[-500:])
log = open(os.path.join(root, "server.log"), "w")
proc = subprocess.Popen([os.path.join(REPO, "cf-ef2"), "-", f"--fold-bundle={TRUNK}", f"--esmc-bundle={TOWER}", "--fast",
                         "--warm=96,800", f"--serve={jobs}"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, EF2_PASSES="21"))
while "serving" not in open(log.name).read():
    if proc.poll() is not None: sys.exit(open(log.name).read()[-800:])
    time.sleep(0.1)
rows = []
for i, (arm, L, f) in enumerate(designs):
    job = os.path.join(jobs, f"{i:04d}"); out = f"{root}/r{i}.pdb"
    with open(job + ".tmp", "w") as fh: fh.write(f"{root}/d{i}\n--out={out}\n--steps=200\n")
    os.rename(job + ".tmp", job + ".job")
    while not os.path.exists(job + ".done"):
        if proc.poll() is not None: sys.exit("ef2 server died: " + open(log.name).read()[-800:])
        time.sleep(0.02)
    _, d, _ = cas(f); _, r, b = cas(out)
    rows.append((arm, L, rmsd(d, r), float(b.mean())))
with open(os.path.join(jobs, "~quit.tmp"), "w") as fh: fh.write("quit\n")
os.rename(os.path.join(jobs, "~quit.tmp"), os.path.join(jobs, "~quit.job")); proc.wait(60)

for L, _ in SPEC:
    for arm in ("off", "on"):
        r = [x for x in rows if x[0] == arm and x[1] == L]
        sc = np.array([x[2] for x in r]); pl = np.array([x[3] for x in r])
        print(f"L={L} {ARMVAR} {arm:3s}  n={len(r):2d}  scRMSD median {np.median(sc):5.2f} mean {sc.mean():5.2f}  designable(<2A) "
              f"{(sc < 2).sum():2d}/{len(r)}  pLDDT mean {pl.mean():5.1f}   each: " + " ".join(f"{v:.1f}" for v in sc))
print("DESIGNABILITY-DONE")
