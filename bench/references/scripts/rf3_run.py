# rf3_run.py <rf3 fold args>: RoseTTAFold3's own CLI, with atomworks' AnnotateCovalentModifications taking the argument
# names this foundry checkout passes (p_reassign_modified_residue, atomize_backbone_modifications) - the two local checkouts
# are out of step; neither is changed. No input here has a modified residue, so the mapping decides nothing.
import sys, time
import atomworks.ml.transforms.covalent_modifications as cm
_init = cm.AnnotateCovalentModifications.__init__
def _compat(self, reassign_modified_residue=True, atomize_modified_residue=True, p_reassign_modified_residue=None,
            atomize_backbone_modifications=None, **kw):
    if p_reassign_modified_residue is not None: reassign_modified_residue = p_reassign_modified_residue >= 0.5
    if atomize_backbone_modifications is not None: atomize_modified_residue = atomize_backbone_modifications
    _init(self, reassign_modified_residue=reassign_modified_residue, atomize_modified_residue=atomize_modified_residue, **kw)
cm.AnnotateCovalentModifications.__init__ = _compat
# ...and Lightning's to_device recursing into a biotite AtomArray and failing to rebuild it (a second version mismatch in
# that environment): tensors are moved, everything else is passed through as it is
import torch
from lightning.fabric import Fabric
def _move(x, device):
    if isinstance(x, torch.Tensor): return x.to(device)
    if isinstance(x, dict): return type(x)((k, _move(v, device)) for k, v in x.items())
    if isinstance(x, list): return [_move(v, device) for v in x]
    if isinstance(x, tuple) and not hasattr(x, "_fields"): return tuple(_move(v, device) for v in x)
    return x
Fabric.to_device = lambda self, obj: _move(obj, self.device)
# ...and a third: this foundry asks to_cif_file for include_entity_poly, which this atomworks does not take - dropped
import inspect, rf3.utils.io as rio
_to_cif = rio.to_cif_file
_known = set(inspect.signature(_to_cif).parameters) | set(inspect.signature(__import__('atomworks.io.utils.io_utils', fromlist=['x']).atom_array_to_file).parameters)
rio.to_cif_file = lambda *a, **k: _to_cif(*a, **{n: v for n, v in k.items() if n in _known})
# ...and each prediction timed, CUDA-synchronised, at the engine's validation step (the model's forward and sampling)
import rf3.inference_engines.rf3 as eng
_orig_run = None
def _timed(method):
    def wrap(self, *a, **k):
        torch.cuda.synchronize(); t0 = time.time(); r = method(self, *a, **k); torch.cuda.synchronize()
        print(f"H2H validation_step {(time.time() - t0) * 1000:.0f} ms", flush=True); return r
    return wrap
import rf3.trainers.rf3 as tr
for cls in (tr.RF3Trainer, tr.RF3TrainerWithConfidence):
    if "validation_step" in cls.__dict__: cls.validation_step = _timed(cls.__dict__["validation_step"])
import rf3.inference_engines.rf3, sys as _sys
_compat_cif = rio.to_cif_file
for _m in list(_sys.modules.values()):
    if getattr(_m, "__name__", "").startswith("rf3") and getattr(_m, "to_cif_file", None) is _to_cif:
        _m.to_cif_file = _compat_cif
from rf3.cli import app
sys.argv = ["rf3"] + sys.argv[1:]
sys.exit(app())
