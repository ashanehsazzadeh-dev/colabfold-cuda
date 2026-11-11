"""The bar train-of3 --check-bf16 is read against: OpenFold3's OWN training step in PyTorch (an openfold-3 checkout, the
full model in train mode, OpenFold3Loss, the backward - bench_of3_torch.py's step) on trained parameters, under float32
and then twice under bf16 autocast (the references' bf16-mixed: parameters float32), the same seed each run so dropout,
noise and every draw agree - and the parameters' gradients compared as --check-bf16 compares them: relRMS over every
gradient as one vector, bf16 against float32 and bf16 against itself, and the tensors holding most of the difference.

    PYTHONPATH=<openfold-3 checkout> ~/venv_protenix/bin/python grad/of3_bf16_reference.py --ckpt=<of3 checkpoint>
        [--tokens=68] [--msa=2] [--templates=1]

OpenFold3's test batch (random_of3_features) at the given shape, its permutation alignment the identity (the batch
carries no ground truth ids; bench_of3_torch.py has why), one cycle.
"""
import argparse
import copy

import torch

from openfold3.core.loss.loss_module import OpenFold3Loss
from openfold3.core.utils.tensor_utils import tensor_tree_map
from openfold3.projects.of3_all_atom.model import OpenFold3 as OpenFold3AllAtom
from openfold3.projects.of3_all_atom.config.model_config import model_config as of3_model_config
from openfold3.tests.utils.data_utils import random_of3_features
import openfold3.projects.of3_all_atom.model as of3_model_module

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tokens", type=int, default=68)
ap.add_argument("--msa", type=int, default=2)
ap.add_argument("--templates", type=int, default=1)
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
config = copy.deepcopy(of3_model_config)
config.settings.blocks_per_ckpt = 1
config.settings.ckpt_intermediate_steps = True
config.architecture.shared.num_recycles = 0
config.architecture.loss_module.diffusion.chunk_size = 16
of3_model_module.safe_multi_chain_permutation_alignment = lambda batch, atom_positions_predicted: None

model = OpenFold3AllAtom(config).cuda().train()
state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
for key in ("ema", "state_dict", "model"):
    if isinstance(state, dict) and key in state and isinstance(state[key], dict): state = state[key]; break
if isinstance(state, dict) and "params" in state: state = state["params"]
state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"{a.ckpt}: {len(state)} tensors loaded, {len(missing)} missing, {len(unexpected)} unexpected")
if len(missing) > len(state) // 10: raise SystemExit("the checkpoint does not fit the model: " + ", ".join(missing[:5]))
loss_fn = OpenFold3Loss(config=config.architecture.loss_module)

torch.manual_seed(0)
batch = tensor_tree_map(lambda t: t.cuda(), random_of3_features(batch_size=1, n_token=a.tokens, n_msa=a.msa, n_templ=a.templates))
names = [n for n, p in model.named_parameters()]


def step(bf16):
    torch.manual_seed(1); torch.cuda.manual_seed(1)
    model.zero_grad(set_to_none=True)
    b = tensor_tree_map(lambda t: t.clone(), batch)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        b, out = model(batch=b)
        loss = loss_fn(batch=b, output=out)
    loss.backward()
    g = {n: (p.grad.detach().double().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float64))
         for n, p in model.named_parameters()}
    print(f"  {'bf16   ' if bf16 else 'float32'}: loss {loss.item():.9f}")
    return g


def rel(x, y):
    num = sum(float(((x[n] - y[n]) ** 2).sum()) for n in names)
    den = sum(float((y[n] ** 2).sum()) for n in names)
    return (num / max(den, 1e-300)) ** 0.5


def where(x, y, what):
    print(f"  {what}:")
    total = sum(float(((x[n] - y[n]) ** 2).sum()) for n in names)
    rows = []
    for n in names:
        d = float(((x[n] - y[n]) ** 2).sum()); own = float((y[n] ** 2).sum())
        rows.append((d, (d / max(own, 1e-300)) ** 0.5, n))
    for d, r, n in sorted(rows, reverse=True)[:8]:
        print(f"    {n:72s} {100 * d / max(total, 1e-300):5.1f}% of the difference, its own relRMS {r:.2e}")


n_atom = int(batch["num_atoms_per_token"].sum().item())
print(f"OpenFold3 (PyTorch {torch.__version__}): {a.tokens} tokens, {n_atom} atoms, {a.msa} MSA rows, {a.templates} templates")
f1 = step(False); b1 = step(True); f2 = step(False); b2 = step(True)
where(b1, f1, "bf16 against float32")
where(b2, b1, "bf16 against bf16")
def per_tensor(x, y, f):
    # (each tensor's own relRMS, those with a gradient - two float runs within 5% - the median, and how many are mostly
    # error: Adam steps each parameter by its own normalised gradient, so a tensor at 0.5 or more steps mostly noise)
    own = lambda a, b, n: (float(((a[n] - b[n]) ** 2).sum()) / float((b[n] ** 2).sum())) ** 0.5
    r = sorted(own(x, y, n) for n in names if float((y[n] ** 2).sum()) > 0 and own(f, y, n) < 0.05)
    return r[len(r) // 2], sum(v > 0.5 for v in r), len(r)


m, bad, cnt = per_tensor(b1, f1, f2)
print(f"OpenFold3's bf16 autocast: every gradient against float32's, relRMS {rel(b1, f1):.3e} "
      f"(two float runs: {rel(f2, f1):.3e}; two bf16 runs: {rel(b2, b1):.3e}); per tensor: median {m:.2e}, "
      f"{bad} of {cnt} with a gradient mostly error (relRMS > 0.5)")
