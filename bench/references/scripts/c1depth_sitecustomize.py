# c1depth: chai-lab's MSA padding depth from CHAI_MSA_DEPTH (default: chai-lab's own 16,384), for the padding test
import os
_d = os.environ.get("CHAI_MSA_DEPTH")
if _d:
    try:
        import chai_lab.data.dataset.all_atom_feature_context as _afc, chai_lab.chai1 as _c1
        _afc.MAX_MSA_DEPTH = int(_d); _c1.MAX_MSA_DEPTH = int(_d)
        print(f"[c1depth] MAX_MSA_DEPTH={_d} pid={os.getpid()}", flush=True)
    except Exception as e:
        print(f"[c1depth] not applied: {e!r}", flush=True)
