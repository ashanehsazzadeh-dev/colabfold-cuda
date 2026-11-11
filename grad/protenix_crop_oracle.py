"""The oracle for grad/protenixcrop.h: Protenix's OWN training crop (CropData, protenix/utils/cropping.py of
bytedance/Protenix) with the options its training dataset passes (all four on), on the tokens test-protenixcrop writes,
under random draws it records - random.choices, torch.randint and torch.randperm wrapped, each draw written down - for
test-protenixcrop --replay to crop with again. Each trial crops around a reference chain or a reference interface (two
chains), as Protenix's sampler hands one over, at crop sizes from 16 to past the entry's whole.

    PYTHONPATH=<Protenix checkout> ~/venv_protenix/bin/python grad/protenix_crop_oracle.py <case dir>
"""
import random
import sys

import biotite.structure as struc
import numpy as np
import torch

import protenix.utils.cropping as cropping
from protenix.data.tokenizer import Token, TokenArray

D = sys.argv[1]
tk = np.fromfile(f"{D}/tokens.bin", dtype=np.float64).reshape(-1, 7)
n = len(tk)

# the atoms: each token's own, its centre its first (only the centre's position, resolution and space are read)
atoms_of = tk[:, 6].astype(int)
A = int(atoms_of.sum())
arr = struc.AtomArray(A)
tokens, at = [], 0
chain_a, res_a, uid_a, lig_a = [], [], [], []
coord = np.zeros((A, 3), dtype=np.float32)
for t in range(n):
    k = atoms_of[t]
    tokens.append(Token(0, atom_indices=list(range(at, at + k)), centre_atom_index=at))
    coord[at:at + k] = tk[t, 1:4]
    chain_a += [int(tk[t, 0])] * k; res_a += [tk[t, 4] > 0] * k; uid_a += [int(tk[t, 5])] * k; lig_a += [False] * k
    at += k
arr.coord = coord
arr.set_annotation("asym_id_int", np.array(chain_a))
arr.set_annotation("is_resolved", np.array(res_a))
arr.set_annotation("ref_space_uid", np.array(uid_a))
arr.set_annotation("is_ligand", np.array(lig_a))
token_array = TokenArray(tokens)

draws = []
_choices, _randint, _randperm = random.choices, torch.randint, torch.randperm


def choices(population, weights=None, k=1):
    v = _choices(range(len(population)), weights=weights, k=k)[0]
    draws.append(f"c {v}")
    return [population[v]]


def randint(*args, **kw):
    lo, hi = (kw["low"], kw["high"]) if "low" in kw else (args[0], args[1])
    v = _randint(lo, hi, (1,))
    draws.append(f"i {int(lo)} {int(hi)} {int(v.item())}")
    return v


def randperm(m, **kw):
    p = _randperm(m)
    draws.append("p " + " ".join(str(int(x)) for x in p))
    return p


cropping.random.choices = choices
cropping.torch.randint = randint
cropping.torch.randperm = randperm

chains = sorted(set(int(c) for c in tk[:, 0]))
rng = np.random.RandomState(3)
lines, raised = [], 0
for trial in range(600):
    random.seed(trial); torch.manual_seed(trial)
    crop_size = [16, 48, 96, 160, 384][trial % 5]
    ref = [int(rng.choice(chains))] if trial % 2 == 0 else sorted(int(c) for c in rng.choice(chains, 2, replace=False))
    draws.clear()
    crop = cropping.CropData(crop_size=crop_size, ref_chain_indices=ref, token_array=token_array, atom_array=arr,
                             method_weights=[0.2, 0.4, 0.4], contiguous_crop_complete_lig=True,
                             spatial_crop_complete_lig=True, drop_last=True, remove_metal=True)
    method = crop.random_crop_method()
    try:
        sel, _ = crop.get_crop_indices(crop_method=method)
    except AssertionError:   # (an interface crop whose two chains never touch: Protenix's own assertion; left out)
        raised += 1
        continue
    lines.append(f"{crop_size} {','.join(map(str, ref))} | " + " ; ".join(draws) + f" | {method} | "
                 + " ".join(str(int(t)) for t in sel))
open(f"{D}/trials.txt", "w").write("\n".join(lines) + "\n")
print(f"{len(lines)} crops by Protenix's CropData written to {D}/trials.txt ({raised} interface crops of chains that never touch raised, as there)")
