# ca_check.py <structure files...>: backbone sanity of a prediction - consecutive CA-CA distances (ideal 3.80 A) and the
# closest non-adjacent CA pair (a collapsed or exploded chain shows here first)
import sys, numpy as np, gemmi
for f in sys.argv[1:]:
    st = gemmi.read_structure(f); ca = np.array([a.pos.tolist() for r in st[0][0] for a in r if a.name == "CA"])
    d = np.linalg.norm(ca[1:] - ca[:-1], axis=1); D = np.linalg.norm(ca[:, None] - ca[None], axis=2); np.fill_diagonal(D, 9e9)
    for k in (1, -1): D[np.arange(max(0, -k), len(ca) - max(0, k)), np.arange(max(0, k), len(ca) + min(0, k))] = 9e9
    print(f"{f.split('/uplift/')[-1].split('/h2h/')[-1][:70]:70s} n={len(ca)} CA-CA {d.mean():.2f}±{d.std():.2f} (min {d.min():.2f}, max {d.max():.2f}) closest non-adjacent {D.min():.2f}")
