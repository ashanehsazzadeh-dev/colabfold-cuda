# rf3_kit_run.py <rf3 fold args>: RoseTTAFold3's own CLI in the Anthropic kit's opt interpreter, each prediction timed
# CUDA-synchronised at the trainer's validation_step - the same boundary as rf3_run.py, without its three version shims
# (the kit's interpreter is at foundry's own pins, where they are not needed).
import sys, time, torch
def _timed(method):
    def wrap(self, *a, **k):
        torch.cuda.synchronize(); t0 = time.time(); r = method(self, *a, **k); torch.cuda.synchronize()
        print(f"H2H validation_step {(time.time() - t0) * 1000:.0f} ms", flush=True); return r
    return wrap
import rf3.trainers.rf3 as tr
n = 0
for cls in (tr.RF3Trainer, tr.RF3TrainerWithConfidence):
    if "validation_step" in cls.__dict__: cls.validation_step = _timed(cls.__dict__["validation_step"]); n += 1
assert n, "no validation_step to time"
from rf3.cli import app
sys.argv = ["rf3"] + sys.argv[1:]
sys.exit(app())
