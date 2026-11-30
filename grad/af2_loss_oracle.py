"""The oracle for grad/af2loss.h: AlphaFold 2's training losses computed by DeepMind's own code (alphafold/model:
folding.py's sidechain_loss, supervised_chi_loss, structural_violation_loss, find_structural_violations and
compute_renamed_ground_truth; all_atom.py's frame_aligned_point_error, atom37_to_frames, atom37_to_torsion_angles and
get_alt_atom14; the MaskedMsa, PredictedLDDT, PredictedAlignedError, ExperimentallyResolved and Distogram heads' loss
methods), in float64, its gradients by jax.grad, on the case grad/test-af2loss writes - and held against the C++ side's
values, gradients and derived truth.

    PYTHONPATH=<an alphafold checkout> ~/.venv-lfjax/bin/python grad/af2_loss_oracle.py <case dir>

Two things are written here rather than called, each a transcription: backbone_loss's body (the C++ side's backbone is a
rotation matrix, where folding.py's takes a quaternion tensor and converts it - the same FAPE call, vmapped over the
iterations, with the same clamped/unclamped mix), and the input pipeline's make_pseudo_beta and atom14 gathers
(tf/data_transforms.py, TensorFlow; atom37_to_atom14 is the JAX twin it uses, and get_alt_atom14's
lines are applied a coordinate at a time, its Vecs-times-array product being a tuple repetition under current JAX). The PAE head reads
the final backbone as a quaternion affine, which it never differentiates, so it is converted here.
"""
import sys

import jax
import jax.numpy as jnp
import ml_collections
import numpy as np

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
import haiku as hk  # noqa: E402
from alphafold.common import residue_constants as rc  # noqa: E402
from alphafold.model import all_atom, folding, modules, quat_affine, r3  # noqa: E402

D = sys.argv[1] + "/"
rd = lambda n: np.fromfile(D + n + ".bin", dtype=np.float64)
L, NL, S, resolution, clamped = rd("meta")
L, NL, S = int(L), int(NL), int(S)
aatype = rd("aatype").astype(np.int32)
batch = {
    "aatype": jnp.asarray(aatype),
    "residue_index": jnp.asarray(rd("residue_index")),
    "all_atom_positions": jnp.asarray(rd("pos37").reshape(L, 37, 3)),
    "all_atom_mask": jnp.asarray(rd("mask37").reshape(L, 37)),
    "seq_mask": jnp.ones(L),
    "resolution": jnp.asarray(resolution),
    "use_clamped_fape": jnp.asarray(clamped),
    "true_msa": jnp.asarray(rd("true_msa").reshape(S, L).astype(np.int32)),
    "bert_mask": jnp.asarray(rd("bert_mask").reshape(S, L)),
}

# ---------------------------------------------------------------- the truth, as the input pipeline derives it
frames = all_atom.atom37_to_frames(batch["aatype"], batch["all_atom_positions"], batch["all_atom_mask"])
batch.update(frames)
# the masks are float32 there, and float32 swallows the 1e-4 FAPE adds to its denominator (40,000 + 1e-4); float64
# here, so that what is held is the formula
batch["rigidgroups_gt_exists"] = batch["rigidgroups_gt_exists"].astype(jnp.float64)
tors = all_atom.atom37_to_torsion_angles(batch["aatype"][None], batch["all_atom_positions"][None], batch["all_atom_mask"][None])
sc_true = tors["torsion_angles_sin_cos"][0, :, 3:, :]
batch["chi_angles"] = jnp.arctan2(sc_true[..., 0], sc_true[..., 1])
batch["chi_mask"] = tors["torsion_angles_mask"][0, :, 3:]
r14to37 = np.zeros([21, 14], np.int32); m14 = np.zeros([21, 14]); r37to14 = np.zeros([21, 37], np.int32); m37 = np.zeros([21, 37])
restypes3 = [rc.restype_1to3[r] for r in rc.restypes] + ["UNK"]
for t, rn in enumerate(restypes3):
    for k, n in enumerate(rc.restype_name_to_atom14_names[rn]):
        if n:
            r14to37[t, k] = rc.atom_order[n]; m14[t, k] = 1; r37to14[t, rc.atom_order[n]] = k; m37[t, rc.atom_order[n]] = 1
batch["residx_atom14_to_atom37"] = jnp.asarray(r14to37[aatype])
batch["residx_atom37_to_atom14"] = jnp.asarray(r37to14[aatype])
batch["atom14_atom_exists"] = jnp.asarray(m14[aatype])
batch["atom37_atom_exists"] = jnp.asarray(m37[aatype])
gt14 = all_atom.atom37_to_atom14(batch["all_atom_positions"], batch)
gt14_exists = all_atom.atom37_to_atom14(batch["all_atom_mask"], batch) * batch["atom14_atom_exists"]
batch["atom14_gt_exists"] = gt14_exists
batch["atom14_gt_positions"] = gt14 * gt14_exists[..., None]
# get_alt_atom14's lines, per coordinate (its Vecs * array product is a tuple repetition under current JAX)
ren = jnp.asarray(all_atom.RENAMING_MATRICES)[batch["aatype"]]
batch["atom14_alt_gt_positions"] = jnp.sum(batch["atom14_gt_positions"][:, :, None, :] * ren[..., None], axis=1)
batch["atom14_alt_gt_exists"] = jnp.sum(gt14_exists[..., None] * ren, axis=1)
amb = np.zeros([21, 14])
for rn, pairs in rc.residue_atom_renaming_swaps.items():
    for a, b in pairs.items():
        amb[restypes3.index(rn), rc.restype_name_to_atom14_names[rn].index(a)] = 1
        amb[restypes3.index(rn), rc.restype_name_to_atom14_names[rn].index(b)] = 1
batch["atom14_atom_is_ambiguous"] = jnp.asarray(amb[aatype])
is_gly = batch["aatype"] == rc.restype_order["G"]
ca, cb = rc.atom_order["CA"], rc.atom_order["CB"]
batch["pseudo_beta"] = jnp.where(is_gly[:, None], batch["all_atom_positions"][:, ca], batch["all_atom_positions"][:, cb])
batch["pseudo_beta_mask"] = jnp.where(is_gly, batch["all_atom_mask"][:, ca], batch["all_atom_mask"][:, cb])
batch["backbone_affine_mask"] = batch["rigidgroups_gt_exists"][:, 0]

worst = {}
def held(name, ours, ref, tol):
    ours, ref = np.asarray(ours, np.float64).reshape(-1), np.asarray(ref, np.float64).reshape(-1)
    scale = max(np.abs(ref).max(), 1e-12)
    err = np.abs(ours - ref).max() / scale
    worst[name] = err
    print(f"  {name:28s} {'ok ' if err <= tol else 'BAD'} rel {err:.2e}  (|ref| {scale:.3g})")
    return err <= tol

ok = True
print("truth")
ok &= held("rigidgroups_gt_frames", rd("t_gt_frames"), batch["rigidgroups_gt_frames"], 1e-12)
ok &= held("rigidgroups_alt_gt_frames", rd("t_alt_frames"), batch["rigidgroups_alt_gt_frames"], 1e-12)
ok &= held("rigidgroups_gt_exists", rd("t_frame_exists"), batch["rigidgroups_gt_exists"], 0)
ok &= held("atom14_gt_positions", rd("t_pos14"), batch["atom14_gt_positions"], 1e-14)
ok &= held("atom14_alt_gt_positions", rd("t_alt_pos14"), batch["atom14_alt_gt_positions"], 1e-14)
ok &= held("atom14_gt_exists", rd("t_exists14"), batch["atom14_gt_exists"], 0)
ok &= held("atom14_alt_gt_exists", rd("t_alt_exists14"), batch["atom14_alt_gt_exists"], 0)
chi = rd("t_chi").reshape(L, 4, 2); cm = np.asarray(batch["chi_mask"])
ok &= held("chi (where masked in)", chi * cm[..., None], np.stack([np.sin(batch["chi_angles"]), np.cos(batch["chi_angles"])], -1) * cm[..., None], 1e-12)
ok &= held("chi_mask", rd("t_chi_mask"), batch["chi_mask"], 0)
ok &= held("pseudo_beta", rd("t_pseudo_beta"), batch["pseudo_beta"], 0)
ok &= held("pseudo_beta_mask", rd("t_pseudo_beta_mask"), batch["pseudo_beta_mask"], 0)

# ---------------------------------------------------------------- the prediction and the loss
pred = {
    "traj": jnp.asarray(rd("traj").reshape(NL, L, 12)),
    "sc_frames": jnp.asarray(rd("sc_frames").reshape(L, 8, 12)),
    "pos14": jnp.asarray(rd("pos14").reshape(L, 14, 3)),
    "angles": jnp.asarray(rd("angles").reshape(NL, L, 7, 2)),
    "unnorm": jnp.asarray(rd("unnorm").reshape(NL, L, 7, 2)),
    "distogram": jnp.asarray(rd("distogram").reshape(L, L, 64)),
    "masked_msa": jnp.asarray(rd("masked_msa").reshape(S, L, 23)),
    "plddt": jnp.asarray(rd("plddt").reshape(L, 50)),
    "resolved": jnp.asarray(rd("resolved").reshape(L, 37)),
    "pae": jnp.asarray(rd("pae").reshape(L, L, 64)),
}
sm_cfg = ml_collections.ConfigDict({
    "fape": {"clamp_distance": 10.0, "loss_unit_distance": 10.0},
    "sidechain": {"atom_clamp_distance": 10.0, "length_scale": 10.0, "weight_frac": 0.5},
    "chi_weight": 0.5, "angle_norm_weight": 0.01, "structural_violation_loss_weight": 1.0,
    "violation_tolerance_factor": 12.0, "clash_overlap_tolerance": 1.5,
})
gcfg = ml_collections.ConfigDict({"zero_init": True, "deterministic": True, "multimer_mode": False})
head_cfg = lambda **k: ml_collections.ConfigDict(k)
W = dict(structure=1.0, distogram=0.3, masked_msa=2.0, plddt=0.01, resolved=0.01, pae=0.1)


def rot_to_quat(R):
    """a rotation matrix's quaternion (w, x, y, z), for the PAE head's QuatAffine (never differentiated)"""
    R = np.asarray(R)
    q = np.zeros(R.shape[:-2] + (4,))
    for idx in np.ndindex(R.shape[:-2]):
        m = R[idx]; t = np.trace(m)
        if t > 0:
            s = np.sqrt(t + 1) * 2; q[idx] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        else:
            i = np.argmax(np.diag(m)); j, k = (i + 1) % 3, (i + 2) % 3
            s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
            v = np.zeros(4); v[0] = (m[k, j] - m[j, k]) / s; v[1 + i] = 0.25 * s; v[1 + j] = (m[j, i] + m[i, j]) / s; v[1 + k] = (m[k, i] + m[i, k]) / s
            q[idx] = v
    return q


def rigids(x):
    return r3.rigids_from_tensor_flat12(x)


def heads_loss(value, batch):
    def f():
        out = {}
        out["masked_msa"] = modules.MaskedMsaHead(head_cfg(num_output=23), gcfg).loss({"logits": value["masked_msa"]}, batch)["loss"]
        out["plddt"] = modules.PredictedLDDTHead(head_cfg(num_bins=50, num_channels=128, filter_by_resolution=True,
                                                          min_resolution=0.1, max_resolution=3.0), gcfg).loss(
            {"structure_module": {"final_atom_positions": value["final_atom_positions"]},
             "predicted_lddt": {"logits": value["plddt"]}}, batch)["loss"]
        out["resolved"] = modules.ExperimentallyResolvedHead(head_cfg(filter_by_resolution=True, min_resolution=0.1,
                                                                      max_resolution=3.0), gcfg).loss({"logits": value["resolved"]}, batch)["loss"]
        out["pae"] = modules.PredictedAlignedErrorHead(head_cfg(max_error_bin=31.0, num_bins=64, num_channels=128,
                                                                filter_by_resolution=True, min_resolution=0.1,
                                                                max_resolution=3.0), gcfg).loss(
            {"structure_module": {"final_affines": value["final_affines"]},
             "predicted_aligned_error": {"logits": value["pae"], "breaks": jnp.linspace(0.0, 31.0, 63)}}, batch)["loss"]
        out["distogram"] = modules.DistogramHead(head_cfg(first_break=2.3125, last_break=21.6875, num_bins=64), gcfg).loss(
            {"logits": value["distogram"], "bin_edges": jnp.linspace(2.3125, 21.6875, 63)}, batch)["loss"]
        return out
    t = hk.transform(f)
    return t.apply({}, None)


gtR = np.asarray(batch["rigidgroups_gt_frames"][:, 0, :9]).reshape(L, 3, 3)
batch["backbone_affine_tensor"] = jnp.concatenate([jnp.asarray(rot_to_quat(gtR)), batch["rigidgroups_gt_frames"][:, 0, 9:]], -1)
final_affine = jnp.concatenate([jnp.asarray(rot_to_quat(np.asarray(pred["traj"][-1, :, :9]).reshape(L, 3, 3))), pred["traj"][-1, :, 9:]], -1)


def total(p):
    ret = {"loss": 0.0}
    # backbone_loss (folding.py), on rotation matrices
    traj = rigids(p["traj"]); gt = rigids(batch["rigidgroups_gt_frames"][:, 0]); m = batch["backbone_affine_mask"]
    fape = lambda clamp: jax.vmap(lambda rr, tt: all_atom.frame_aligned_point_error(
        rr, gt, m, tt, gt.trans, m, l1_clamp_distance=clamp, length_scale=10.0))(traj, traj.trans)
    u = batch["use_clamped_fape"]
    bb = fape(10.0) * u + fape(None) * (1 - u)
    ret["fape"] = bb[-1]
    ret["loss"] += jnp.mean(bb)
    bbmean = jnp.mean(bb)
    value = {"final_atom14_positions": p["pos14"]}
    value.update(folding.compute_renamed_ground_truth(batch, p["pos14"]))
    value["sidechains"] = {"frames": rigids(p["sc_frames"].reshape(1, L, 8, 12)),
                           "atom_pos": r3.vecs_from_tensor(p["pos14"][None]),
                           "angles_sin_cos": p["angles"], "unnormalized_angles_sin_cos": p["unnorm"]}
    sc = folding.sidechain_loss(batch, value, sm_cfg)
    ret["loss"] = (1 - 0.5) * ret["loss"] + 0.5 * sc["loss"]
    folding.supervised_chi_loss(ret, batch, value, sm_cfg)
    value["violations"] = folding.find_structural_violations(batch, p["pos14"], sm_cfg)
    before = ret["loss"]
    folding.structural_violation_loss(ret, batch, value, sm_cfg)
    viol = ret["loss"] - before
    a37 = all_atom.atom14_to_atom37(p["pos14"], batch) * batch["atom37_atom_exists"][:, :, None]
    h = heads_loss({**p, "final_atom_positions": a37, "final_affines": final_affine}, batch)
    tot = W["structure"] * ret["loss"] + sum(W[k] * h[k] for k in ("distogram", "masked_msa", "plddt", "resolved", "pae"))
    parts = jnp.stack([bbmean, ret["fape"], sc["loss"], ret["chi_loss"], ret["angle_norm_loss"], viol,
                       h["distogram"], h["masked_msa"], h["plddt"], h["resolved"], h["pae"], ret["loss"], tot])
    return tot, (parts, value["alt_naming_is_better"])


(tot, (parts, alt)), grads = jax.value_and_grad(total, has_aux=True)(pred)
print("renaming")
ok &= held("alt_naming_is_better", rd("t_alt_better"), alt, 0)
print("values")
names = ["bb fape (mean)", "bb fape (last)", "sc fape", "chi", "angle norm", "violation", "distogram", "masked msa",
         "plddt", "resolved", "pae", "structure", "total"]
vals = rd("values")
# find_structural_violations casts its atom mask to float32 itself, and the 1e-6 its means add to a mask's sum is lost
# there (199 + 1e-6 is 199 in float32): the violation, and what it reaches, differ by that epsilon over the count
loose = {"violation": 1e-8, "structure": 1e-8, "total": 1e-8}
for n, a, b in zip(names, vals, np.asarray(parts)):
    ok &= held(n, a, b, loose.get(n, 1e-10))
print("gradients")
for k, f in [("traj", "g_traj"), ("sc_frames", "g_sc_frames"), ("pos14", "g_pos14"), ("angles", "g_angles"),
             ("unnorm", "g_unnorm"), ("distogram", "g_distogram"), ("masked_msa", "g_masked_msa"), ("plddt", "g_plddt"),
             ("resolved", "g_resolved"), ("pae", "g_pae")]:
    ok &= held("d/d " + k, rd(f), grads[k], 1e-8 if k == "pos14" else 1e-9)
print("ALL HELD" if ok else "SOME DIFFER")
sys.exit(0 if ok else 1)
