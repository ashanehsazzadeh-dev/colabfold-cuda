# boltz_run.py <boltz predict args>: genuine Boltz-2's own CLI with Boltz2.predict_step timed (CUDA-synchronised) per input
import sys, time, torch
import boltz.model.models.boltz2 as b2
_ps = b2.Boltz2.predict_step
def timed(self, *a, **k):
    torch.cuda.synchronize(); t0 = time.time(); r = _ps(self, *a, **k); torch.cuda.synchronize()
    print(f"H2H predict_step {(time.time() - t0) * 1000:.0f} ms", flush=True); return r
b2.Boltz2.predict_step = timed
from boltz.main import cli
sys.argv = ["boltz"] + sys.argv[1:]
cli()
