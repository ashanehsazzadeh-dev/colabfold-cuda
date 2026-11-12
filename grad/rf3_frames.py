"""RoseTTAFold3's frames for atomised tokens (its PAE's: atomworks' get_rf2aa_atom_frames, RF2AA's rule - each atom's
frame a path of three bonded atoms through it, chosen by the atoms' element priority), computed by atomworks' own
function for a featurised input, for train-rf3's confidence stage (rf3loss.h's Frames).

    ~/venv_rf3/bin/python grad/rf3_frames.py <example dir>      (its input/ and example.txt, make_of3_example.py's)

Each chain's atomised tokens (ligands, modified residues - one atom a token) are one molecule (RF3's pn_unit), its
graph the input's token bonds between them (the components' own and the declared links between them), nodes in token
order; an atom's element its RF2AA code. Writes <example dir>/frames.txt - `token a b c`, the whole input's token
indices of an atomised token and its frame's three, none for an atom with no frame - and adds frames= to example.txt's
lines. RF3 takes the frames after its crop; these are the whole molecule's, the same unless a crop cuts it.
"""
import os
import sys

import networkx as nx
import numpy as np
from atomworks.ml.transforms.atom_frames import NUM2AA, get_rf2aa_atom_frames

d = sys.argv[1]
idx = {}
for line in open(os.path.join(d, "input", "model.idx")).read().splitlines():
    p = line.split()
    if len(p) >= 3: idx[p[1]] = (p[0], p[2:])
blob = open(os.path.join(d, "input", "model.bin"), "rb").read()
def arr(name):
    kind, (off, cnt) = idx[name][0], idx[name][1][:2]
    return np.frombuffer(blob, dtype=np.float32 if kind == "t" else np.int32, count=int(cnt), offset=4 * int(off))
n, dense = int(idx["batch.tokens"][1][0]), int(idx["batch.dense"][1][0])
asym = arr("batch.asymId"); lig = arr("batch.isLigand"); mod = arr("batch.isModified")
elem = arr("batch.refElement").reshape(n, dense); exists = arr("batch.predDenseAtomMask").reshape(n, dense) > 0
bonds = arr("batch.bondMatrix").reshape(n, n) > 0
SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb "
           "Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl "
           "Pb Bi Po At Rn Fr Ra Ac Th Pa U").split()
def code(z):
    s = SYMBOLS[z - 1] if 1 <= z <= len(SYMBOLS) else "ATM"
    return NUM2AA.index(s) if s in NUM2AA else NUM2AA.index("ATM")
lines = []
for c in sorted(set(asym.tolist())):
    toks = [t for t in range(n) if asym[t] == c and (lig[t] or mod[t])]
    if not toks: continue
    for t in toks: assert exists[t].sum() == 1, f"token {t}: an atomised token of {exists[t].sum()} atoms"
    seq = np.array([code(int(elem[t][np.argmax(exists[t])])) for t in toks])
    g = nx.Graph()
    for a in range(len(toks)):
        for b in range(a + 1, len(toks)):
            if bonds[toks[a], toks[b]]: g.add_edge(a, b)
    fr = get_rf2aa_atom_frames(seq, g).numpy()
    for a in range(len(toks)):
        offs = fr[a, :, 0]
        if (fr[a] == np.array([[0, 1]] * 3)).all(): continue      # (no frame)
        lines.append(f"{toks[a]} " + " ".join(str(toks[a + int(o)]) for o in offs))
with open(os.path.join(d, "frames.txt"), "w") as f: f.write("\n".join(lines) + ("\n" if lines else ""))
ex = os.path.join(d, "example.txt")
if os.path.exists(ex):
    out = [l if " frames=" in l else f"{l} frames={os.path.abspath(os.path.join(d, 'frames.txt'))}" for l in open(ex).read().splitlines() if l]
    open(ex, "w").write("\n".join(out) + "\n")
print(f"{len(lines)} atomised tokens framed -> {os.path.join(d, 'frames.txt')}")
