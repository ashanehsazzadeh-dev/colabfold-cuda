"""The oracle for grad/boltz2crop.h: Boltz's OWN training crop (BoltzCropper.crop, src/boltz/data/crop/boltz.py of
jwohlwend/boltz's cp branch - the v2 branch's with its neighbourhood loop fixed) on the entry test-boltz2crop writes,
under random draws it records - numpy's RandomState wrapped, each randint(n) and choice(list) written as (n, value) -
for test-boltz2crop --replay to crop with again. And the entry's interfaces from Boltz's own compute_interfaces
(scripts/process/mmcif.py), against the ones test-boltz2crop found.

    PYTHONPATH=<cp checkout>/src ~/venv_boltz/bin/python grad/boltz2_crop_oracle.py <case dir> <cp checkout>
"""
import dataclasses
import importlib.util
import sys
import types

import numpy as np

from boltz.data.crop.boltz import BoltzCropper
from boltz.data.types import Chain, Interface, TokenV2

D, CP = sys.argv[1], sys.argv[2]
rd = lambda path: np.fromfile(path, dtype=np.float64)
tk = rd(f"{D}/tokens.bin").reshape(-1, 7)
at = rd(f"{D}/atoms.bin").reshape(-1, 5)
ours = [tuple(int(v) for v in p) for p in rd(f"{D}/ours_ifaces.bin").reshape(-1, 2)]
n = len(tk)

# the chains in order (Boltz's chain index is the asym id here: both number them in order from 0)
asyms = list(dict.fromkeys(int(a) for a in tk[:, 0]))
assert asyms == list(range(len(asyms))), asyms
chains = np.zeros(len(asyms), dtype=Chain)
atom_chain = at[:, 0].astype(int)
for c in asyms:
    chains[c]["asym_id"] = c
    chains[c]["atom_num"] = int((atom_chain == c).sum())

# the interfaces, by Boltz's own function
spec = importlib.util.spec_from_file_location("boltz_process_mmcif", f"{CP}/scripts/process/mmcif.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)
atom_data = np.zeros(len(at), dtype=[("coords", np.float32, 3), ("is_present", bool)])
atom_data["coords"] = at[:, 1:4]
atom_data["is_present"] = at[:, 4] > 0
theirs = sorted((int(a), int(b)) for a, b in mm.compute_interfaces(atom_data, chains))
same_ifaces = theirs == sorted(ours)
print(f"interfaces: {len(theirs)} by Boltz's compute_interfaces, {len(ours)} here  {'same' if same_ifaces else 'DIFFER'}")
interfaces = np.array(theirs, dtype=Interface)

tokens = np.zeros(n, dtype=TokenV2)
tokens["token_idx"] = np.arange(n)
tokens["asym_id"] = tk[:, 0].astype(int)
tokens["res_idx"] = tk[:, 1].astype(int)
tokens["center_coords"] = tk[:, 2:5]
tokens["resolved_mask"] = tk[:, 5] > 0
tokens["atom_num"] = tk[:, 6].astype(int)


@dataclasses.dataclass
class Data:   # (what BoltzCropper.crop reads of a TokenizedTraining)
    tokens: np.ndarray
    bonds: np.ndarray
    structure: object


structure = types.SimpleNamespace(mask=np.ones(len(asyms), dtype=bool), chains=chains, interfaces=interfaces)
data = Data(tokens, np.zeros(0, dtype=[("token_1", "i4"), ("token_2", "i4")]), structure)


class Recorded:   # (numpy's RandomState, as trainingv2.py hands the cropper np.random, each draw written down)
    def __init__(self, seed):
        self.r, self.draws = np.random.RandomState(seed), []

    def randint(self, k):
        v = int(self.r.randint(k)); self.draws.append((k, v)); return v

    def choice(self, a):
        i = int(self.r.randint(len(a))); self.draws.append((len(a), i)); return a[i]


cropper = BoltzCropper(min_neighborhood=0, max_neighborhood=40)
lines = []
for seed in range(400):
    mode = seed % 3   # (a drawn interface or chain, the sampler's chain, the sampler's interface)
    max_tokens = [24, 64, 128, 384][seed // 3 % 4]
    max_atoms = [0, 400, 3456][seed // 12 % 3]
    pick = np.random.RandomState(10_000 + seed)
    chain_id = int(pick.randint(len(asyms))) if mode == 1 else None
    interface_id = int(pick.randint(len(interfaces))) if mode == 2 and len(interfaces) else None
    rec = Recorded(seed)
    out = cropper.crop(data, max_tokens=max_tokens, random=rec, chain_id=chain_id, interface_id=interface_id,
                       max_atoms=max_atoms or None)
    pair = tuple(int(v) for v in interfaces[interface_id]) if interface_id is not None else (-1, -1)
    lines.append(f"{max_tokens} {max_atoms} {-1 if chain_id is None else chain_id} {pair[0]} {pair[1]} | "
                 + " ".join(f"{k} {v}" for k, v in rec.draws) + " | " + " ".join(str(int(t)) for t in out.tokens["token_idx"]))
open(f"{D}/trials.txt", "w").write("\n".join(lines) + "\n")
print(f"{len(lines)} crops by Boltz's BoltzCropper written to {D}/trials.txt")
sys.exit(0 if same_ifaces else 1)
