"""The weight walk of a released ESMFold2 trunk read from af3-any-model's blob as published (ef2/src/walks.inc).

cf-ef2 reads biohub's ESMFold2 and ESMFold2-Fast from sokrypton/af3-any-model's esmfold2/<name>.bin.zst and its
<name>.lm.npz (the language-model shim) - the same weights LocalFold's float32 export of biohub's checkpoint holds,
under haiku's names and layouts: layer stacks, (in, out) matrices, fused projections. This writes, for each tensor the
port reads (the export's names), where it lies in the blob - found by VALUE against that export, element for element,
so a walk line exists only for a tensor that matched exactly:

    b <name> <source> <first> <n>                                a contiguous run of a record
    p <name> <n> v 2 R C <dst> C 1 <source> <offset> <rs> <cs>   an R x C window of a record (a stack slice, a
                                                                 transpose, a column or row range)
    m <name> <value>                                             the export's manifest numbers (meta/...), and each
                                                                 tensor's shape (<name>#r, <name>#k) as a bundle has it

    z <name> <n>                                                 zeros (a pair-bias offset the blob folds away, below)

and two exceptions, each marked by a meta line and undone in the port: lm/combine, which the blob holds already
softmaxed (f/lm/combineSoftmaxed, shim.cuh), and distogram/bias, which it holds halved (f/distogram/halfBias,
trunk.cuh).
Sources are the loader's names: a blob record's `scope/name`, the npz's arrays `lm/<key>`.

    ~/.venv-lfjax/bin/python ef2/make_walk.py <name> <blob.bin.zst> <export dir> >> walks.inc   (af3-any-model's
    converters/common.py read_blob on the path; run for esmfold2 and esmfold2_fast)
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.expanduser("~/beta/af3am-src/converters"))
from common import read_blob  # noqa: E402

key, blob, export = sys.argv[1], sys.argv[2], sys.argv[3]
recs = {f"{s}/{n}": np.asarray(a) for s, n, a in read_blob(blob) if s != "__meta__" and not n.endswith("__q_scale")}
npz = blob.replace(".bin.zst", ".lm.npz")
for k, a in np.load(npz).items(): recs["lm/" + k] = a
recs = {k: a.astype(np.float32) if a.dtype != np.float32 else a for k, a in recs.items()}
m = json.load(open(os.path.join(export, "manifest.json")))


def load(name):
    r = m["tensors"][name]
    n = int(np.prod(r["shape"])) if r["shape"] else 1
    with open(os.path.join(export, r["file"]), "rb") as f:
        f.seek(r.get("byteOffset", 0)); raw = f.read(4 * n)
    return np.frombuffer(raw, np.float32).reshape(r["shape"] or [1])


# each record's matrix views: (base element, rows, cols) of the record itself and of each leading-axis slice
views = []
for src, a in recs.items():
    flat = a.ravel()
    L = a.shape[-1] if a.ndim else 1
    views.append((src, 0, flat.size // L, L))
    if a.ndim >= 3:
        per = int(np.prod(a.shape[1:]))
        views += [(src, i * per, per // L, L) for i in range(a.shape[0])]
index = {}            # a value's bits -> where it occurs (record, flat index), for placing a window
for src, a in recs.items():
    flat = a.ravel()
    u, at = np.unique(flat.view(np.uint32), return_index=True)
    for v, i in zip(u.tolist(), at.tolist()):
        index.setdefault(v, []).append((src, i))
        if len(index[v]) > 64: index[v] = index[v][:64]


def place(b2):
    """an exact view of the R x C block b2: (source, offset, row stride, col stride) with
    b2[r][c] = flat[offset + r rs + c cs], or None - anchored on the block's rarest value"""
    R, C = b2.shape
    bits = b2.view(np.uint32)
    vals, at, counts = np.unique(bits, return_index=True, return_counts=True)
    order = np.lexsort((np.array([len(index.get(int(v), [])) or 1 << 30 for v in vals]), counts))
    for k in order[:3]:
        ra, ca = divmod(int(at[k]), C)
        for src, j in index.get(int(vals[k]), []):
            flat = recs[src].ravel(); L = recs[src].shape[-1] if recs[src].ndim else 1
            for rs, cs in ((L, 1), (1, L), (C, 1)):
                off = j - ra * rs - ca * cs
                last = off + (R - 1) * rs + (C - 1) * cs
                if off < 0 or last >= flat.size: continue
                idx = off + np.arange(R)[:, None] * rs + np.arange(C)[None, :] * cs
                if np.array_equal(flat[idx], b2): return src, off, rs, cs
    return None


def occurrences(v):
    """(record, flat index) where the float v occurs: the index's first 64, or every one where it holds more"""
    hits = index.get(int(np.float32(v).view(np.uint32)), [])
    if len(hits) < 64: return hits
    out = []
    for src, a in recs.items():
        out += [(src, int(i)) for i in np.flatnonzero(a.ravel() == v)[:4096]]
    return out


def segments(v):
    """a vector as consecutive runs of records, each contiguous or strided by its record's row (a transpose):
    [(c0, length, source, offset, stride)], longest runs first - None where some element is in no record"""
    C, out, c = v.size, [], 0
    while c < C:
        best = None
        for src, j in occurrences(v[c]):
            flat = recs[src].ravel(); L = recs[src].shape[-1] if recs[src].ndim else 1
            for cs in sorted({1, L}):
                k = 0
                while c + k < C and j + k * cs < flat.size and flat[j + k * cs] == v[c + k]: k += 1
                if best is None or k > best[1]: best = (c, k, src, j, cs)
        if best is None: return None
        out.append(best); c += best[1]
    return out


# rows the blob does not hold and the port never reads, left to the zeroed tensor - by name, never silently:
# ESMFold2's MSA class 0, which biohub's alphabet leaves unused (the featuriser writes it only past the end of an
# alignment row shorter than its query, which a valid A3M never has); af3-any-model's converter drops it too
UNREAD_ROWS = {("msaEncoder/embed", 0)}
current = [None]


def pieces(b2):
    """b2 as exact views: [(r0, c0, R, C, source, offset, rs, cs)] - whole, else in column blocks, else in row runs
    (each row whole or in column blocks); None where some part is in no record"""
    R, C = b2.shape
    q = place(b2)
    if q: return [(0, 0, R, C) + q]
    for k in (2, 3, 4, 6, 8):
        if C % k: continue
        w = C // k; parts = [place(b2[:, c * w:(c + 1) * w]) for c in range(k)]
        if all(parts): return [(0, c * w, R, w) + parts[c] for c in range(k)]
    if R == 1:
        sg = segments(b2[0])
        return None if sg is None else [(0, c0, 1, k, src, off, 0, cs) for c0, k, src, off, cs in sg]
    out = []
    for r in range(R):
        if not b2[r].any(): continue      # (a zero row: written as zeros)
        rp = pieces(b2[r:r + 1])
        if rp is None and (current[0], r) in UNREAD_ROWS: continue
        if rp is None: return None
        out += [(r + a, c0, rr, cc, src, off, rs, cs) for a, c0, rr, cc, src, off, rs, cs in rp]
    # consecutive rows from consecutive places merge into one run
    merged = []
    for p in out:
        if merged:
            m_ = merged[-1]
            if (p[1], p[3], p[4], p[7]) == (m_[1], m_[3], m_[4], m_[7]) and p[0] == m_[0] + m_[2] and \
               (m_[2] == 1 or p[5] == m_[5] + m_[2] * m_[6]) and p[2] == 1:
                rs = p[5] - m_[5] if m_[2] == 1 else m_[6]
                merged[-1] = (m_[0], m_[1], m_[2] + 1, m_[3], m_[4], m_[5], rs, m_[7]); continue
        merged.append(p)
    return merged


# the diffusion transformer's pair bias: biohub normalises the pair once a block (scale and offset) and projects it to the
# block's heads; af3-any-model holds AF3's form, one shared LayerNorm (scale 1, no offset) and the blocks' projections
# with each block's scale folded in (rows scaled by it) and its offset dropped - offset @ W is a per-head constant on
# every logit of a row, which the softmax removes. So a block reads the shared scale, a zero offset and its folded
# projection: the same attention, checked here against the export before a line is written
TX = "diffuser/~/diffusion_head/transformer/"
PAIR_LN, PAIR_W = TX + "pair_input_layer_norm/scale", TX + "__layer_stack_with_per_layer/pair_logits_projection/weights"


def distogram_bias_lines(name):
    """the distogram's bias: AF3's half_logits adds it to each half of half + half^T, so the blob holds the export's
    over two exactly - read as published, marked, and doubled by the port (trunk.cuh's distogramBias)"""
    src = "diffuser/distogram_head/half_logits/bias"
    if name != "distogram/bias" or src not in recs: return None
    if not np.array_equal(recs[src] * 2, load(name)): sys.exit(f"{key}: the distogram's bias is not the export's over two")
    return ["m f/distogram/halfBias 1", f"b f/{name} {src} 0 {recs[src].size}"]


def pair_bias_lines(name):
    import re
    hit = re.fullmatch(r"diffusion/tokenBlocks/(\d+)/attention/pair(NormScale|NormOffset|BiasWeights)", name)
    if not hit or PAIR_W not in recs: return None
    blk, part = int(hit.group(1)), hit.group(2)
    W, sc = recs[PAIR_W], recs[PAIR_LN]
    S, Cz, P, H = W.shape
    wb = W[blk // P, :, blk % P, :]
    g, w = load(f"diffusion/tokenBlocks/{blk}/attention/pairNormScale"), load(f"diffusion/tokenBlocks/{blk}/attention/pairBiasWeights")
    if not (np.all(sc == 1) and np.abs(wb - g[:, None] * w).max() <= 1e-6 * np.abs(w).max()):
        sys.exit(f"{key}: block {blk}'s pair bias is not its export's with the scale folded in")
    dst = "f/" + name
    if part == "NormScale": return [f"b {dst} {PAIR_LN} 0 {Cz}"]
    if part == "NormOffset": return [f"z {dst} {Cz}"]
    off = (blk // P) * Cz * P * H + (blk % P) * H
    return [f"p {dst} {Cz * H} v 2 {Cz} {H} 0 {H} 1 {PAIR_W} {off} {P * H} 1"]


out, unplaced, partial = [], [], []
for block in ("trunk", "languageModel"):
    for k, v in m.get(block, {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool): out.append(f"m meta/{k} {v!r}")
        elif isinstance(v, bool): out.append(f"m meta/{k} {int(v)}")
out.append("m f/lm/combineSoftmaxed 1")
for name in m["tensors"]:
    # (every tensor's shape, as a bundle's loader records it - the port reads dims through "<name>#k")
    shape = m["tensors"][name]["shape"]
    out.append(f"m f/{name}#r {len(shape)}")
    out += [f"m f/{name}#{k} {d}" for k, d in enumerate(shape)]
    pb = pair_bias_lines(name) or distogram_bias_lines(name)
    if pb: out += pb; continue
    b = load(name); n = b.size; dst = "f/" + name; current[0] = name
    if name == "lm/combine":
        out.append(f"b {dst} lm/combine 0 {n}")
        continue
    b2 = b.reshape(-1, b.shape[-1]) if b.ndim > 1 else b.reshape(1, -1)
    R, C = b2.shape
    ps = pieces(b2)
    if ps is None:
        unplaced.append((name, list(b.shape))); continue
    covered = sum(rr * cc for _, _, rr, cc, *_ in ps)
    if len(ps) == 1 and (ps[0][6], ps[0][7]) == (C, 1) and covered == n:
        out.append(f"b {dst} {ps[0][4]} {ps[0][5]} {n}"); continue
    if covered != n: partial.append((name, n - covered))
    for r0, c0, rr, cc, src, off, rs, cs in ps:
        out.append(f"p {dst} {n} v 2 {rr} {cc} {r0 * C + c0} {C} 1 {src} {off} {rs} {cs}")
# (a gathered tensor starts zeroed - common.cuh's upload clears every p record before its gathers - so the rows the
# export holds as zeros, which the blob does not store, are simply not written: coordsLinear's three, biohub's own zeros)
if partial: print(f"{key}: zero rows left to the zeroed tensor in " + ", ".join(f"{n} ({z})" for n, z in partial), file=sys.stderr)
if unplaced:
    sys.exit(f"{key}: {len(unplaced)} tensors not in the blob: " + ", ".join(f"{n} {s}" for n, s in unplaced))
print(f"// {key}: {len(m['tensors'])} tensors from {os.path.basename(blob)}, generated by ef2/make_walk.py - do not edit")
print(f"inline const std::vector<std::string>& walk_{key}() {{")
print("  static const std::vector<std::string> lines = {")
for l in out: print(f"    {json.dumps(l)},")
print("  };\n  return lines;\n}")
