"""RoseTTAFold3's own losses on test-of3loss's case: models/rf3/src/rf3/loss/af3_losses.py (RosettaCommons foundry)
imported and called - not a transcription - with autograd for every gradient, against grad/rf3loss.h's and of3loss.h's
(rf3Lddt) values and gradients, which train-rf3 uses for RF3's recipe (recipe_rf3.h).

    ~/venv_rf3/bin/python grad/rf3_loss_reference.py <case dir>     (foundry and atomworks installed there)

  - DiffusionLoss as RF3's training config builds it (trainer/loss/losses/diffusion_loss.yaml: weight 4, sigma_data 16,
    alpha_dna 5, alpha_rna 5, alpha_ligand 10, edm_lambda true, se3_invariant_loss true, no clamp): 4 x (w(sigma) mse
    + smooth LDDT), one sample at the case's sigma
  - distogram_loss: 65 classes, over the case's representative atoms
  - the noise start (rf3::noiseStart): atomworks' place_unresolved_token_atoms_on_token_representative_atom and
    place_unresolved_token_on_closest_resolved_token_in_sequence on the case's atoms, whole tokens and a chain out
"""
import sys

import numpy as np
import torch
from rf3.loss.af3_losses import DiffusionLoss, distogram_loss

torch.set_default_dtype(torch.float64)
D = sys.argv[1]
rd = lambda name: np.fromfile(f"{D}/{name}.bin", dtype=np.float64)
vals, rv = rd("values"), rd("rf3Values")
n, dense = int(vals[10]), int(vals[11])
sigma = vals[9]
exists = rd("exists").astype(bool).reshape(n, dense)
tok = rd("tok").reshape(n, 7)
slots = [t * dense + k for t in range(n) for k in range(dense) if exists[t, k]]
tok_of = torch.tensor([s // dense for s in slots])
flat = lambda v, w: v.reshape(n * dense, w)[slots]
T = lambda v: torch.tensor(np.asarray(v, dtype=np.float64))
x = T(flat(rd("x"), 3)); xt = T(flat(rd("xt"), 3)); gm = T(flat(rd("gm"), 1)[:, 0]) > 0

worst = 0.0
def check(what, mine, ref, bar):
    global worst
    e = abs(mine - ref) / max(abs(ref), 1e-12); worst = max(worst, e / bar)
    print(f"  {what:22s} C++ {mine:.10f}  RF3 {ref:.10f}  rel {e:.2e}")
def grad_check(what, mine, ref, bar):
    global worst
    e = float(np.sqrt(np.sum((mine - ref) ** 2) / max(np.sum(ref ** 2), 1e-300))); worst = max(worst, e / bar)
    print(f"  {what:22s} gradient relRMS {e:.2e}")

# ---- the diffusion loss
loss = DiffusionLoss(weight=4.0, sigma_data=16.0, alpha_dna=5.0, alpha_rna=5.0, alpha_ligand=10.0, edm_lambda=True,
                     se3_invariant_loss=True, clamp_diffusion_loss=False)
xv = x.clone()[None].requires_grad_(True)
f = {"is_dna": torch.tensor(tok[:, 0] > 0), "is_rna": torch.tensor(tok[:, 1] > 0), "is_ligand": torch.tensor(tok[:, 2] > 0),
     "atom_to_token_map": tok_of}
total, parts = loss({"f": f, "t": T([sigma])}, {"X_L": xv}, {"X_gt_L": xt[None], "crd_mask_L": gm[None]})
total.backward()
check("smooth LDDT", rv[1], float(parts["smoothed_lddt_loss"]), 1e-9)
check("diffusion total", rv[2], total.item(), 1e-6)
grad_check("d total / d x", flat(rd("dxRf3"), 3), xv.grad[0].numpy(), 1e-6)

# ---- the distogram
rep = flat(rd("rep"), 1)[:, 0] > 0
order = np.argsort(np.array(slots)[rep])      # (one representative a token, in token order)
xr = xt[torch.tensor(rep)][order]; mr = gm[torch.tensor(rep)][order]
assert len(xr) == n, f"{len(xr)} representative atoms for {n} tokens"
lg = torch.tensor(rd("lD65").reshape(n, n, 65), requires_grad=True)
l = distogram_loss(lg, xr, mr, torch.nn.CrossEntropyLoss(reduction="none"))
l.backward()
check("distogram (65)", rv[3], l.item(), 1e-9); grad_check("d distogram / d logits", rd("gD65").reshape(n, n, 65), lg.grad.numpy(), 1e-9)

# ---- the noise start: atomworks' own placement functions on the case's atoms (featurize_unresolved_residues.py)
import biotite.structure as struc
from atomworks.ml.transforms.featurize_unresolved_residues import (
    place_unresolved_token_atoms_on_token_representative_atom, place_unresolved_token_on_closest_resolved_token_in_sequence)
AF3_NAMES = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
             "THR", "TRP", "TYR", "VAL", "UNK", "GAP", "A", "G", "C", "U", "DA", "DG", "DC", "DT", "N"]
names_raw = rd("names").reshape(n, dense, 4).astype(int)
gmS = flat(rd("gmS"), 1)[:, 0] > 0
A = len(slots)
arr = struc.AtomArray(A)
arr.atom_name = np.array(["".join(chr(c + 32) for c in names_raw[s // dense, s % dense] if c > 0) for s in slots])
atomized = (tok[:, 2] > 0) | (tok[:, 3] > 0)
arr.res_name = np.array(["LIG" if atomized[t] else AF3_NAMES[int(tok[t, 5])] for t in tok_of.numpy()])
arr.res_id = tok_of.numpy() + 1
arr.chain_id = np.array([str(int(tok[t, 4])) for t in tok_of.numpy()])
arr.set_annotation("chain_iid", arr.chain_id.copy())
arr.set_annotation("atomize", atomized[tok_of.numpy()])
arr.set_annotation("occupancy", gmS.astype(float))
c = xt.numpy().copy(); c[~gmS] = np.nan
arr.set_annotation("coord_to_be_noised", c)
arr = place_unresolved_token_atoms_on_token_representative_atom(arr, annotation_to_update="coord_to_be_noised")
arr = place_unresolved_token_on_closest_resolved_token_in_sequence(arr, annotation_to_update="coord_to_be_noised",
                                                                    annotation_to_copy="coord_to_be_noised")
ref = np.nan_to_num(arr.get_annotation("coord_to_be_noised"))
mine = flat(rd("rf3Start"), 3)
moved = int((~gmS).sum())
e = float(np.abs(mine - ref).max())
worst = max(worst, e / 1e-12)
print(f"  noise start            {moved} unresolved atoms placed, worst |difference| {e:.1e}")

ok = worst < 1
print(f"worst {worst:.2e} of each bar  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
