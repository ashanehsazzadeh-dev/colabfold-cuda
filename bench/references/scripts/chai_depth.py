# chai_fair.py: Chai-1 0.6.1 timed fairly - its exported modules loaded once and kept (load_exported cached), resident
# (low_memory=False, its own option), and only run_folding_on_context timed (trunk, diffusion, confidence, writing - not
# the ESM2 embedding or the featurisation, which ours does not time either). Second of two runs per case.
import json, os, sys, time, pathlib, shutil, functools, torch
sys.path.append(os.path.expanduser("~/h2h/pydeps"))          # pyarrow for the alignment, outside the env
os.environ.setdefault("CHAI_DOWNLOADS_DIR", os.path.expanduser("~/chai1_weights"))
import chai_lab.chai1 as c1
# chai_depth.py: chai_fair.py with chai-lab's MSA padding depth set by CHAI_MSA_DEPTH (chai-lab pads every MSA to 16,384 rows)
import chai_lab.data.dataset.all_atom_feature_context as _afc
_D = int(os.environ.get("CHAI_MSA_DEPTH", "16384")); _afc.MAX_MSA_DEPTH = _D; c1.MAX_MSA_DEPTH = _D
c1.load_exported = functools.lru_cache(maxsize=None)(c1.load_exported)
_fold = c1.run_folding_on_context; LAST = []
def timed(*a, **k):
    torch.cuda.synchronize(); t0 = time.time(); r = _fold(*a, **k); torch.cuda.synchronize()
    LAST.append((time.time() - t0) * 1000); return r
c1.run_folding_on_context = timed
from chai_lab.data.parsing.msas.aligned_pqt import merge_a3m_in_directory
# Chai's per-database quota is a groupby().apply() that pandas 3 (which this env borrows from venv_boltz) returns without
# the grouping column, and Chai then sorts on it: the same quota is applied here and Chai is handed the table without its
# own quota step. Neither environment is changed.
import tempfile, pandas as pd
import chai_lab.data.parsing.msas.aligned_pqt as apq, chai_lab.data.dataset.msas.load as msaload
from chai_lab.data.parsing.msas.data_source import MSADataSource
_parse = apq.parse_aligned_pqt_to_msa_context
def _parse_fixed(path, quota_sizes=apq.msa_dataset_source_to_quota):
    if quota_sizes is None: return _parse(path, None)
    t = pd.read_parquet(path)
    parts = [g.head(quota_sizes.get(MSADataSource(k), 1_000_000) - 1) for k, g in t.groupby("source_database", sort=False)]
    q = pd.concat(parts).reset_index(drop=True)
    q = pd.concat([t.iloc[:1], q[q.index.isin(q.index) & ~(q["source_database"] == "query")]]).reset_index(drop=True) if t.iloc[0]["source_database"] == "query" else q
    f = tempfile.NamedTemporaryFile(suffix=".aligned.pqt", delete=False).name; q.to_parquet(f)
    return _parse(f, None)
apq.parse_aligned_pqt_to_msa_context = _parse_fixed; msaload.parse_aligned_pqt_to_msa_context = _parse_fixed
cases = json.load(open("cases.json")); only = sys.argv[1:] or list(cases); res = {}
for name in only:
    seq, a3m = cases[name]
    d = pathlib.Path(f"chai_depth{_D}/{name}").absolute(); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    fasta = d / "in.fasta"; fasta.write_text(f">protein|name=A\n{seq}\n"); msa_dir = None
    if a3m:
        m = d / "msa_src"; m.mkdir(); shutil.copy(a3m, m / "uniref90_hits.a3m"); merge_a3m_in_directory(str(m)); msa_dir = m
    LAST.clear()
    for rep in range(2):
        torch.cuda.reset_peak_memory_stats()
        c1.run_inference(fasta_file=fasta, output_dir=d / f"out{rep}", use_esm_embeddings=True, msa_directory=msa_dir,
                         num_trunk_recycles=4, num_diffn_timesteps=200, num_diffn_samples=1, seed=42, device="cuda:0", low_memory=False)
    res[name] = {"first_ms": round(LAST[0]), "warm_ms": round(LAST[1]), "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
    print("chai1 depth", _D, name, res[name], flush=True)
json.dump(res, open(f"chai_depth{_D}.json", "w"), indent=1)
