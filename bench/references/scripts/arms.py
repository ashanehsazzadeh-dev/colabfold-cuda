# arms.py <arm> [model]: warm.py's upstream() timing of biohub's esm (ESMFold2.1, 512 tokens, 4 passes, 68 steps, backend
# "fast") with esm's own documented extras: bf16dit = ESMFOLD2_BF16_DIT_GEMM=1 (set before esm is imported, as its docstring
# says), compile = model.apply_torch_compile() (its default mode "fixed_seqlen"). Warm = the second fold, as warm.py.
import sys, os, json, types, tempfile
arm = sys.argv[1]; model = sys.argv[2] if len(sys.argv) > 2 else "ef2.1"
if "bf16dit" in arm: os.environ["ESMFOLD2_BF16_DIT_GEMM"] = "1"
sys.path.insert(0, os.path.expanduser("~/ef21a")); import bench
if "compile" in arm:
    from esm.models.esmfold2 import EsmFold2Model, EsmFold2ExperimentalModel
    for cls in (EsmFold2Model, EsmFold2ExperimentalModel):
        _fp = cls.from_pretrained.__func__
        def fp(c, *a, _fp=_fp, **k):
            m = _fp(c, *a, **k); m.apply_torch_compile(); print("arms: apply_torch_compile() applied", flush=True); return m
        cls.from_pretrained = classmethod(fp)
seq = json.load(open("/home/ubuntu/h2h/bucket/cases.json"))["b512"][0]
args = types.SimpleNamespace(model=model, checkpoint=bench.UPSTREAM[model], loop_list=[3], backends=("none" if "compile" in arm else "fast"), steps=68)  # esm: torch.compile does not stack with the fused kernels
bench.rmsd = lambda *a, **k: None
work = tempfile.mkdtemp(prefix="ef21-", dir=os.path.expanduser("~/ef21a/work-" + model))
rows = bench.upstream(args, [("b512", ["A"], [seq], None)], work)
print("ARM", arm, model, [round(r["ms"]) for r in rows], flush=True)
