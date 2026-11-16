"""The oracle for grad/boltz2contact.h and .cuh.

1. The sampler: Boltz's OWN process_token_features (src/boltz/data/feature/featurizerv2_train.py of jwohlwend/boltz's cp
   branch - the pocket and contact conditioning blocks are all of its random draws) on the entry test-boltz2contact
   writes, on hundreds of sub-entries (the whole entry, one chain, a contiguous run of tokens) and option sets, under
   random draws it records - numpy's RandomState wrapped, each random(), choice(), randint(), geometric() and
   choice(size=k, replace=False) written down - with the contact_conditioning class and contact_threshold it made, for
   test-boltz2contact --replay to sample again and compare.
2. The module: Boltz's own ContactConditioning (boltz.model.modules.trunkv2, pip boltz 2.2.1 - identical to cp's) with
   the checkpoint's trunk weights, on a few of those features (one padded with Boltz's pad_dim), in float64 and float32.

    PYTHONPATH=<cp checkout>/src ~/venv_boltz/bin/python grad/boltz2_contact_oracle.py <case dir> [<boltz2_conf.ckpt>]
"""
import os
import sys
import types

import numpy as np
import torch

from boltz.data import const
from boltz.data.feature import featurizerv2_train as F
from boltz.data.types import Chain, Connection, TokenBondV2, TokenV2

D = sys.argv[1]
CKPT = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/.boltz/boltz2_conf.ckpt")
rd = lambda path: np.fromfile(path, dtype=np.float64)
tk = rd(f"{D}/tokens.bin").reshape(-1, 5)     # asym, res, mol, resolved, atoms
at = rd(f"{D}/atoms.bin").reshape(-1, 4)      # x, y, z, present - each token's existing atoms, in token order
N = len(tk)
start = np.concatenate([[0], np.cumsum(tk[:, 4].astype(int))])
assert start[-1] == len(at)


def entry(sub):
    """A featuriser Input of the tokens `sub` (indices into the entry, ascending), their atoms re-based."""
    sub = np.asarray(sub)
    tokens = np.zeros(len(sub), dtype=TokenV2)
    rows, a0 = [], 0
    for k, t in enumerate(sub):
        tokens[k]["token_idx"] = t
        tokens[k]["asym_id"] = int(tk[t, 0])
        tokens[k]["res_idx"] = int(tk[t, 1])
        tokens[k]["mol_type"] = int(tk[t, 2])
        tokens[k]["resolved_mask"] = tk[t, 3] > 0
        tokens[k]["atom_idx"] = a0
        tokens[k]["atom_num"] = int(tk[t, 4])
        rows.append(at[start[t]:start[t + 1]])
        a0 += int(tk[t, 4])
    rows = np.concatenate(rows) if rows else np.zeros((0, 4))
    atoms = np.zeros(len(rows), dtype=[("coords", np.float32, 3), ("is_present", bool)])
    atoms["coords"] = rows[:, :3]
    atoms["is_present"] = rows[:, 3] > 0
    asyms = sorted(set(int(a) for a in tokens["asym_id"]))
    chains = np.zeros(len(asyms), dtype=Chain)
    for k, a in enumerate(asyms):
        chains[k]["asym_id"] = a
        chains[k]["res_num"] = len(set(int(r) for r, b in zip(tokens["res_idx"], tokens["asym_id"]) if b == a))
    structure = types.SimpleNamespace(atoms=atoms, chains=chains, bonds=np.zeros(0, dtype=Connection))
    return types.SimpleNamespace(tokens=tokens, bonds=np.zeros(0, dtype=TokenBondV2), structure=structure, record=None)


class Recorded:   # numpy's RandomState, as trainingv2.py hands the featuriser np.random, each draw written down
    def __init__(self, seed):
        self.r, self.draws = np.random.RandomState(seed), []

    def random(self, size=None):
        v = self.r.random(size)
        for x in np.atleast_1d(v):
            self.draws.append(f"U {float(x)!r}")
        return v

    def randint(self, k):
        v = int(self.r.randint(k)); self.draws.append(f"P {k} {v}"); return v

    def geometric(self, p):
        v = int(self.r.geometric(p)); self.draws.append(f"G {p!r} {v}"); return v

    def choice(self, a, size=None, replace=True):
        a = np.asarray(a)
        if size is None:
            i = int(self.r.randint(len(a))); self.draws.append(f"P {len(a)} {i}"); return a[i]
        assert not replace
        idx = self.r.choice(len(a), size=size, replace=False)
        self.draws.append(f"S {len(a)} {size} " + " ".join(str(int(i)) for i in idx))
        return a[idx]


chains_of = {}
for t in range(N):
    chains_of.setdefault(int(tk[t, 0]), []).append(t)
chain_ids = sorted(chains_of)
lines, raised, conditioned, classes = [], 0, 0, np.zeros(5, int)
keep = []   # (trial, sub, features) for the module
for seed in range(1000):
    pick = np.random.RandomState(50_000 + seed)
    mode = seed % 3
    if mode == 0:
        sub = list(range(N))
    elif mode == 1:
        sub = chains_of[chain_ids[pick.randint(len(chain_ids))]]
    else:
        L = int(pick.randint(30, 160)); a = int(pick.randint(0, max(1, N - L)))
        sub = list(range(a, min(N, a + L)))
    pp = [0.15, 0.5, 0.9][pick.randint(3)]
    cp = [0.15, 0.5, 0.9][pick.randint(3)]
    gp = [0.3, 0.0, 0.9][pick.randint(3)]
    lig, ppc = bool(pick.randint(4) == 0), bool(pick.randint(4) == 0)
    rec = Recorded(seed)
    try:
        f = F.process_token_features(entry(sub), rec, binder_pocket_conditioned_prop=pp, contact_conditioned_prop=cp,
                                     binder_pocket_cutoff_min=4.0, binder_pocket_cutoff_max=20.0,
                                     binder_pocket_sampling_geometric_p=gp, only_ligand_binder_pocket=lig,
                                     only_pp_contact=ppc)
        cls = f["contact_conditioning"].argmax(-1).numpy()
        thr = f["contact_threshold"].numpy()
        base = int(np.bincount(cls.ravel(), minlength=5).argmax())
        ii, jj = np.nonzero((cls != base) | (thr != 0))
        out = f"{base} " + " ".join(f"{i} {j} {cls[i, j]} {float(thr[i, j])!r}" for i, j in zip(ii, jj))
        classes += np.bincount(cls.ravel(), minlength=5)
        conditioned += base != const.contact_conditioning_info["UNSPECIFIED"] or len(ii) > 0
        if len(ii) and len(sub) <= 160 and len(keep) < 3 and len(set(cls.ravel())) >= 2:
            keep.append((seed, f))
    except ValueError as e:   # (np.min of a zero-size array: a chain with no present atom)
        out, raised = "R", raised + 1
    lines.append(f"{pp!r} {cp!r} {gp!r} {int(lig)} {int(ppc)} | {len(sub)} " + " ".join(map(str, sub)) + " | "
                 + " ".join(rec.draws) + " | " + out)
open(f"{D}/trials.txt", "w").write("\n".join(lines) + "\n")
print(f"{len(lines)} samples by Boltz's process_token_features: {conditioned} conditioned, {raised} raised; pairs by class "
      f"(unspecified, unselected, pocket>binder, binder>pocket, contact) {classes.tolist()}")

# ---- the module, on the checkpoint's trunk weights: pip boltz's (cp's model package wants cuequivariance), so the cp
# checkout leaves sys.path and its modules are forgotten
# (the directory the cp checkout's `boltz` was imported from: <src>/boltz/data/feature/featurizerv2_train.py)
CP_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(F.__file__)))))
sys.path[:] = [q for q in sys.path if "boltz-cp" not in q and os.path.abspath(q or ".") != CP_SRC]
for name in [k for k in sys.modules if k == "boltz" or k.startswith("boltz.")]:
    del sys.modules[name]
from boltz.model.modules.trunkv2 import ContactConditioning   # noqa: E402

sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
P = "contact_conditioning."
mod = ContactConditioning(token_z=128, cutoff_min=4.0, cutoff_max=20.0)
mod.load_state_dict({k[len(P):]: v for k, v in sd.items() if k.startswith(P)})
names = ["encoding_unspecified", "encoding_unselected", "encoder.weight", "encoder.bias", "fourier_embedding.proj.weight",
         "fourier_embedding.proj.bias"]
np.concatenate([sd[P + k].float().numpy().ravel() for k in names]).astype(np.float32).tofile(f"{D}/weights.bin")

# one more: an all-UNSPECIFIED example, and the first kept one padded by 7 tokens as Boltz's pad_dim pads
cases = [(t, f["contact_conditioning"], f["contact_threshold"]) for t, f in keep]
t0, oh0, th0 = cases[0]
pad = 7
ohp = torch.zeros(oh0.shape[0] + pad, oh0.shape[1] + pad, 5, dtype=oh0.dtype); ohp[:oh0.shape[0], :oh0.shape[1]] = oh0
thp = torch.zeros(th0.shape[0] + pad, th0.shape[1] + pad); thp[:th0.shape[0], :th0.shape[1]] = th0
cases.append((-1, ohp, thp))
n1 = 40
cases.append((-2, torch.nn.functional.one_hot(torch.zeros(n1, n1, dtype=torch.long), 5), torch.zeros(n1, n1)))
with open(f"{D}/modules.txt", "w") as fh:
    for k, (t, oh, th) in enumerate(cases):
        cls = torch.where(oh.sum(-1) > 0, oh.argmax(-1), torch.full(oh.shape[:2], -1))
        n = oh.shape[0]
        np.concatenate([cls.numpy().ravel().astype(np.float64), th.numpy().ravel().astype(np.float64)]).tofile(f"{D}/module{k}_in.bin")
        for dt, tag in ((torch.float64, "f64"), (torch.float32, "f32")):
            m = mod.to(dt)
            with torch.no_grad():
                y = m({"contact_conditioning": oh[None].to(dt), "contact_threshold": th[None].to(dt)})[0]
            y.double().numpy().tofile(f"{D}/module{k}_{tag}.bin")
        fh.write(f"{n} {t}\n")
        print(f"module case {k}: {n} tokens (trial {t}), classes {torch.bincount(cls.ravel() + 1, minlength=6).tolist()} "
              "(padded, unspecified .. contact)")
