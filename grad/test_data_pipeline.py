#!/usr/bin/env python3
"""The training data pipeline's own checks: make_of3_example.py's distillation lines and alignments, and train-of3's
in-order draw - each asserted, PASS or FAIL.

    ~/venv/bin/python grad/test_data_pipeline.py <work dir> [--bundle=model-openbind0-f32]

  - --distillation: a predicted model of one chain (a PDB file - OpenFold3's monomer format - and an mmCIF) is one whole
    line, set= its kind, no resolution (the confidence losses off), the truth's B-factor column the model's own (its
    pLDDT: RF3 masks by it); a complex refuses.
  - rosettafold3: featuriser= (its arguments make the input again - the builder checks) and, with --mirror, mirror=: the
    mirror image's truth the entry's through z atom for atom, every residue but a glycine a D form (or MIRn) in its
    job; 7M5W (DNA) no mirror image.
  - alignments: 1BRS with each chain's <label>.a3m and <label>.uniprot.a3m (UniProt headers, one species shared by both
    proteins and one by each protein's copies alone) pairs by species - paired rows past the query - and the same
    without the .uniprot.a3m files pairs nothing.
  - sample_in_order (with --bundle): two monomer-distillation lines and a PDB line; the monomer draws alternate in the
    file's order, the position is kept beside the checkpoint and a resume continues it, and a resume without it refuses.
"""
import os
import re
import subprocess
import sys

import gemmi

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
work = os.path.abspath(sys.argv[1])
bundle = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--bundle=")), "")
os.makedirs(work, exist_ok=True)
PY = sys.executable
ok = True


def check(what, cond, detail=""):
    global ok
    ok = ok and cond
    print(f"  {what}: {'ok' if cond else 'FAILED'}{(' - ' + detail) if detail else ''}")


def build(src, out, *extra):
    r = subprocess.run([PY, os.path.join(HERE, "make_of3_example.py"), src, out, *extra], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def unzst(name):
    out = os.path.join(work, name)
    if not os.path.exists(out): subprocess.run(["zstd", "-dqf", os.path.join(REPO, "fixtures", "rcsb", name + ".zst"), "-o", out], check=True)
    return out


def meta(input_dir, key):
    for line in open(os.path.join(input_dir, "model.idx"), "rb").read().decode("latin1").splitlines():
        p = line.split()
        if len(p) >= 3 and p[0] == "m" and p[1] == key: return float(p[2])
    return None


# ---- distillation lines
print("distillation:")
for kind, src in (("monomer", os.path.join(REPO, "fixtures", "6mrr-crystal.pdb")), ("afdb", unzst("6mrr.cif"))):
    out = os.path.join(work, f"d-{kind}")
    rc, log = build(src, out, "--family=openbind0", f"--distillation={kind}")
    lines = open(os.path.join(out, "example.txt")).read().split("\n")[:-1] if rc == 0 else []
    b = [float(l.split()[6]) for l in open(os.path.join(out, "truth.txt"))] if rc == 0 else []
    check(f"{kind} from {os.path.basename(src)}", rc == 0 and len(lines) == 1 and f"set={kind}" in lines[0]
          and "resolution=" not in lines[0] and "preferred=" not in lines[0] and b and max(b) > 0,
          f"{len(lines)} line(s), {len(b)} truth atoms" if rc == 0 else log.strip().splitlines()[-1])
rc, log = build(unzst("7m5w.cif"), os.path.join(work, "d-bad"), "--family=openbind0", "--distillation=monomer")
check("a complex refuses", rc != 0 and "wants one protein chain" in log)

# ---- RF3's lines: featuriser=, and the mirror image
print("rosettafold3:")
import json
out = os.path.join(work, "r-1brs")
rc, log = build(unzst("1brs.cif"), out, "--family=rosettafold3", "--whole", "--mirror")
line = open(os.path.join(out, "example.txt")).read() if rc == 0 else ""
check("featuriser= and mirror=", rc == 0 and " featuriser=" in line and " mirror=" in line and "the input again" in log,
      "" if rc == 0 else log.strip().splitlines()[-1])
if rc == 0:
    key = lambda l: tuple(l.split()[:3])
    t0 = {key(l): l.split() for l in open(os.path.join(out, "truth.txt"))}
    t1 = {key(l): l.split() for l in open(os.path.join(out, "mirror", "truth.txt"))}
    through_z = t0.keys() == t1.keys() and all(abs(float(t1[k][5]) + float(t0[k][5])) < 1e-3 and t1[k][3:5] == t0[k][3:5] for k in t0)
    check("the mirror's truth through z", through_z, f"{len(t0)} and {len(t1)} atoms")
    job = json.load(open(os.path.join(out, "mirror", "job.json")))
    d_forms = True
    for entry in job["sequences"]:
        e = entry.get("protein")
        if not e: continue
        mods = {m["ptmPosition"]: m["ptmType"] for m in e.get("modifications", [])}
        d_forms = d_forms and all((p in mods) == (c != "G") for p, c in enumerate(e["sequence"], start=1))
    check("every residue but glycine a D form", d_forms)
rc, log = build(unzst("7m5w.cif"), os.path.join(work, "r-7m5w"), "--family=rosettafold3", "--whole", "--mirror")
check("no mirror image with DNA", rc == 0 and "no mirror image" in log and " mirror=" not in open(os.path.join(work, "r-7m5w", "example.txt")).read())

# ---- alignments: species pairing from <label>.uniprot.a3m
print("alignments:")
cif = unzst("1brs.cif")
st = gemmi.read_structure(cif); st.setup_entities()
seq = {sc: gemmi.one_letter_code(e.full_sequence) for e in st.entities if e.entity_type == gemmi.EntityType.Polymer for sc in e.subchains}
paired_rows = {}
for with_uniprot in (True, False):
    d = os.path.join(work, f"a3m-{int(with_uniprot)}"); os.makedirs(d, exist_ok=True)
    for sc, s in seq.items():
        mut = lambda k: s[:k] + ("A" if s[k] != "A" else "G") + s[k + 1:]
        open(os.path.join(d, f"{sc}.a3m"), "w").write(f">query\n{s}\n>hit\n{mut(5)}\n")
        alone = "BACAM" if len(s) > 100 else "HUMAN"
        if with_uniprot:
            open(os.path.join(d, f"{sc}.uniprot.a3m"), "w").write(f">query\n{s}\n>tr|P1|P1_ECOLI\n{mut(3)}\n>tr|P2|P2_{alone}\n{mut(7)}\n")
    out = os.path.join(work, f"p-{int(with_uniprot)}")
    rc, log = build(cif, out, "--family=openbind0", "--whole", f"--a3m-dir={d}")
    paired_rows[with_uniprot] = meta(os.path.join(out, "input"), "batch.pairedRows") if rc == 0 else None
check("paired by species", (paired_rows[True] or 0) > 1, f"{paired_rows[True]} paired rows")
check("no UniProt hits, no pairing", (paired_rows[False] or 0) <= 1, f"{paired_rows[False]} paired rows")

# ---- sample_in_order
if bundle:
    print("sample_in_order:")
    mono2 = os.path.join(work, "d-monomer2")
    build(unzst("6mrr.cif"), mono2, "--family=openbind0", "--distillation=monomer")
    pdb = os.path.join(work, "pdb-6mrr")
    build(unzst("6mrr.cif"), pdb, "--family=openbind0", "--whole")
    mix = os.path.join(work, "mix.txt")
    with open(mix, "w") as f:
        for d in (os.path.join(work, "d-monomer"), mono2, pdb): f.write(open(os.path.join(d, "example.txt")).read())
    ck = os.path.join(work, "ck")
    for p in (ck, ck + ".order.0"):
        if os.path.exists(p): os.remove(p)
    base = [os.path.join(HERE, "train-of3"), f"--bundle={bundle}", "--family=openbind0", f"--examples={mix}", "--samples=2",
            "--lr=1e-5", "--warmup=1", "--batch=1"]
    drawn = lambda out: [m.split("/")[-2] for m in re.findall(r"^  (/\S+/input):", out, re.M)]
    r1 = subprocess.run(base + ["--steps=8", f"--save={ck}"], capture_output=True, text=True)
    first = drawn(r1.stdout)
    mono = [x for x in first if x.startswith("d-monomer")]
    alternate = all(mono[i] == ("d-monomer" if i % 2 == 0 else "d-monomer2") for i in range(len(mono)))
    check("monomer lines in order", r1.returncode == 0 and len(mono) >= 2 and alternate, " ".join(first))
    kept = open(ck + ".order.0").read().split() if os.path.exists(ck + ".order.0") else []
    check("position kept", kept == ["monomer", str(len(mono))], " ".join(kept))
    r2 = subprocess.run(base + ["--steps=4", f"--resume={ck}"], capture_output=True, text=True)
    mono2_ = [x for x in drawn(r2.stdout) if x.startswith("d-monomer")]
    cont = all(mono2_[i] == ("d-monomer" if (len(mono) + i) % 2 == 0 else "d-monomer2") for i in range(len(mono2_)))
    check("a resume continues it", r2.returncode == 0 and cont, " ".join(mono2_))
    os.remove(ck + ".order.0")
    r3 = subprocess.run(base + ["--steps=1", f"--resume={ck}"], capture_output=True, text=True)
    check("a resume without it refuses", r3.returncode != 0 and ".order.0" in r3.stderr)

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
