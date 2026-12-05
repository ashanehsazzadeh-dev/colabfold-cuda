"""AlphaFold 2's main Evoformer stack, its forward and its input gradient, in JAX at three precisions on one input -
float64 (the reference), float32 at 'highest' matmul precision, and the reference's own BF16 mode - for
grad/compare-af2-stack to hold the native stack to, in float32 and BF16, on the same scale.

    <python with af3-any-model> grad/compare_af2_stack_jax.py --out <dir> --params <dir with params_*.npz> \
        --reference <af3-any-model checkout> [--model model_1_multimer_v3] [--blocks 48] [--L 128 --S 64]

Every block rematerialised (hk.remat, as AF2 trains), weights frozen: the vjp is to the inputs only, which is what a
design loop takes. The loss is sum(msa_out * ct_msa) + sum(pair_out * ct_pair) with fixed random cotangents, zero on
the padded tail (as oracle_af2_block.py, whose reasons hold here). Written in af3's model.idx/model.bin format:
  p/b<k>/<module>/<param>   in/*   ct/*   out/msa out/pair g/msa g/pair (float64's, rounded once)
  jax32/<out|g>/<msa|pair>  jaxbf/<out|g>/<msa|pair>   the other two arms
  time/jax32_ms time/jaxbf_ms   forward + vjp, jitted, the median of 5 after a warm-up
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "af2"))
from oracle import write_native  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--model", default="model_1_multimer_v3")
  ap.add_argument("--params", required=True)
  ap.add_argument("--reference", required=True)
  ap.add_argument("--blocks", type=int, default=48)
  ap.add_argument("--L", type=int, default=128)
  ap.add_argument("--S", type=int, default=64)
  ap.add_argument("--pad", type=int, default=3)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  sys.argv = sys.argv[:1]
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  sys.path[:0] = [os.path.join(args.reference, "src")]

  import jax
  jax.config.update("jax_enable_x64", True)
  import jax.numpy as jnp
  import haiku as hk
  from alphafold3.af2.model import config as af2config
  from alphafold3.af2.model import modules, utils

  cfg = af2config.model_config(args.model)
  c = cfg.model.embeddings_and_evoformer.evoformer
  gc = cfg.model.global_config
  gc.subbatch_size = None

  prefix = "alphafold/alphafold_iteration/evoformer/evoformer_iteration/"
  raw = np.load(os.path.join(args.params, "params_" + args.model + ".npz"))
  names = ["blk%d" % i for i in range(args.blocks)]
  params = {}
  for k in raw.keys():
    if k.startswith(prefix):
      mod, name = k[len(prefix):].split("//")
      for i, nm in enumerate(names):
        params.setdefault(nm + "/" + mod, {})[name] = np.asarray(raw[k][i], np.float64)

  def stack(bf16):
    def fn(msa, pair, msa_mask, pair_mask):
      gc.bfloat16 = bf16
      dt = jnp.bfloat16 if bf16 else msa.dtype
      act = {"msa": msa.astype(dt), "pair": pair.astype(dt)}
      masks = {"msa": msa_mask.astype(dt), "pair": pair_mask.astype(dt)}
      for nm in names:
        def one(a, nm=nm):
          return modules.EvoformerIteration(c, gc, is_extra_msa=False, name=nm)(
              a, masks, use_dropout=False, safe_key=modules.prng.SafeKey(jax.random.PRNGKey(0)))
        one = hk.remat(one)
        if bf16:
          with utils.bfloat16_context():
            act = one(act)
        else:
          act = one(act)
      return act["msa"].astype(msa.dtype), act["pair"].astype(pair.dtype)
    return hk.transform(fn)

  L, S = args.L, args.S
  rng = np.random.default_rng(args.seed)
  msa = rng.normal(size=(S, L, 256)); pair = rng.normal(size=(L, L, 128))
  rmask = np.ones(L); rmask[L - args.pad:] = 0
  msa_mask = np.tile(rmask, (S, 1)); msa_mask[S - 1, : L // 2] = 0
  pair_mask = np.outer(rmask, rmask)
  ct_msa = rng.normal(size=(S, L, 256)); ct_pair = rng.normal(size=(L, L, 128))
  ct_msa[:, L - args.pad:] = 0; ct_pair[L - args.pad:] = 0; ct_pair[:, L - args.pad:] = 0

  def arm(dtype, bf16, precision):
    f = stack(bf16)
    cast = lambda t: jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype), t)
    p, m, z, mm, pm, cm, cz = cast(params), cast(msa), cast(pair), cast(msa_mask), cast(pair_mask), cast(ct_msa), cast(ct_pair)

    @jax.jit
    def call(p, m, z):
      with jax.default_matmul_precision(precision):
        (om, oz), vjp = jax.vjp(lambda m, z: f.apply(p, None, m, z, mm, pm), m, z)
        gm, gz = vjp((cm, cz))
      return om, oz, gm, gz
    out = jax.block_until_ready(call(p, m, z))
    ts = []
    for _ in range(5):
      t0 = time.perf_counter(); jax.block_until_ready(call(p, m, z)); ts.append((time.perf_counter() - t0) * 1e3)
    return [np.asarray(x, np.float64) for x in out], float(np.median(ts))

  ref, t64 = arm(jnp.float64, False, "highest")
  j32, t32 = arm(jnp.float32, False, "highest")
  jbf, tbf = arm(jnp.float32, True, "default")

  def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).sum() / max((b ** 2).sum(), 1e-300)))
  keys = ["out/msa", "out/pair", "g/msa", "g/pair"]
  for name, got in [("float32 (highest)", j32), ("BF16", jbf)]:
    print("JAX %-18s against float64: " % name + "  ".join("%s %.2e" % (k, rel(g, r)) for k, g, r in zip(keys, got, ref)))
  print("JAX forward + vjp: float32 %.1f ms, BF16 %.1f ms (float64 %.1f)" % (t32, tbf, t64))

  f32 = lambda x: np.asarray(x, np.float32).ravel()
  arrays = {}
  for mod, d in params.items():
    for name, v in d.items():
      arrays["p/b" + mod.split("/", 1)[0][3:] + "/" + mod.split("/", 1)[1] + "/" + name] = f32(v)
  for name, v in [("in/msa", msa), ("in/pair", pair), ("in/msa_mask", msa_mask), ("in/pair_mask", pair_mask),
                  ("ct/msa", ct_msa), ("ct/pair", ct_pair)]:
    arrays[name] = f32(v)
  for k, r, a, b in zip(keys, ref, j32, jbf):
    arrays[k] = f32(r); arrays["jax32/" + k] = f32(a); arrays["jaxbf/" + k] = f32(b)
  arrays["time/jax32_ms"] = np.array([t32], np.float32)
  arrays["time/jaxbf_ms"] = np.array([tbf], np.float32)
  for k, v in [("nblocks", args.blocks), ("L", L), ("S", S), ("cm", 256), ("extra", 0), ("opm_first", 1 if c.outer_product_mean.first else 0)]:
    arrays["meta/" + k] = np.array([v], np.float32)
  write_native(args.out, arrays)
  print(args.out, len(arrays), "arrays")


if __name__ == "__main__":
  main()
