# Training AlphaFold 2 natively: the plan and the log

`grad/` already has AlphaFold 2's whole backward (the embedder, both Evoformer stacks, the template embedders, the
structure module, every head; held to af3-any-model's JAX). What it lacks is the training program around it. This is
that work.

**References.** DeepMind's own code is the oracle for everything it released: the losses, the truth's derivation and
the structure module (`alphafold/model`; run here from steineggerlab/alphafold `origin/main`, extracted to
`~/af2-loss-ref` with `git archive`, under `~/.venv-lfjax`). DeepMind never released the training loop or its data
pipeline's sampling, so OpenFold (aqlaboratory/openfold, `~/openfold-af2`, a shallow clone) is the guide for those:
`openfold/config.py` (the presets, AF2 supplement Table 4), `openfold/data/` (cropping, MSA sampling, block deletion,
masking, recycling), `train_openfold.py` and `openfold/utils/lr_schedulers.py`.

## The recipe (OpenFold's `initial_training`, then `finetuning` / `finetuning_ptm`)

| | initial | fine-tune |
|---|---|---|
| crop | 256, contiguous | 384 |
| MSA clusters / extra | 128 / 1,024 | 512 / 5,120 |
| templates | up to 4, subsampled from the top 20 | same |
| recycling | uniform 1..4 iterations, the gradient through the last; MSA resampled each | same |
| MSA masking | 15% (10% profile, 10% uniform, 10% kept), block deletion 30% x 5 | same |
| FAPE clamp | clamped with probability 0.9 | same |
| loss weights | distogram 0.3, masked MSA 2.0, pLDDT 0.01, FAPE 1 (backbone 0.5, side chain 0.5), chi 0.5 + angle norm 0.01, violation 0, experimentally resolved 0 | violation 1, experimentally resolved 0.01 (pTM: + PAE 0.1) |
| scaling | the loss times sqrt(min(sequence length, crop)) | same |
| optimiser | Adam, lr 1e-3, linear warmup over 1,000 steps, x0.95 every 50,000 after 50,000; gradient clipped to norm 0.1; EMA 0.999 | lr 5e-4 |
| dropout | as the model's config (pair 0.25, MSA 0.15, structure module 0.1) | same |
| distillation | 75% self-distillation examples | same |

## Milestones

1. **The losses** - done (2026-11-30). `grad/af2loss.h`: the truth from atom37 and every loss with its gradient into
   the model's outputs, on the host in float64. `grad/test-af2loss` + `grad/af2_loss_oracle.py` hold it to DeepMind's
   own functions under `jax.grad`; see below.
2. **The structure module's training outputs** - done (2026-11-30). Every iteration's side chain (the chi and
   angle-norm losses read all eight), the last iteration's eight group frames out with their cotangent (the side-chain
   FAPE), the fold iteration's dropout, and `stopRotGradient` held to DeepMind's module; see below.
3. **An example.** mmCIF + A3M (+ templates) to AF2's features through the native featuriser (cpp/featurise), plus the
   truth (atom37 from the mmCIF); the crop; cluster/extra sampling, block deletion and BERT masking - held to
   OpenFold's `data_transforms.py` on fixed seeds where it can be.
4. **`grad/train-af2`.** The forward (test_af2model.cu's composition) with recycling, the losses, the backward,
   clipping, Adam, EMA, checkpoints; `--stage=initial|finetune|finetune-ptm`, starting from random init or from a
   released `params_model_*.npz`.
5. **The smoke gate.** From released weights a step must not move the loss much; from perturbed weights the loss must
   fall on one structure; a short run on a handful of structures.

## Log

### 2026-11-30: the losses, held to DeepMind's code

`grad/gen_af2train_tables.py` writes `grad/af2train_tables.inc` from `alphafold.common.residue_constants` (atom14 and
atom37, the rigid groups' base atoms and ambiguity, chi atoms and periodicity, the renaming swaps, van der Waals radii,
the within-residue bounds at tolerance 1.5 A and factor 12, the peptide statistics).

`grad/test-af2loss --pdb=<file> --out=<dir> [--clamped=u]` derives the truth from a crystal and builds a prediction
around it (every iteration's backbone perturbed, the first past the 10 A clamp; group frames and atoms perturbed, half
the ambiguous residues in their alternative naming; angles near the truth's with random norms; random logits and a
BERT-masked MSA), then `grad/af2_loss_oracle.py <dir>` runs DeepMind's functions on the same inputs:

| | 1BRS, 200 residues over two chains, clamp mix 0.7 | 5CAJ, 510, clamped | 5CAJ, unclamped |
|---|---|---|---|
| the derived truth (frames, alternative frames, atom14 and its renaming, chi, pseudo-beta) | exact (chi 1e-14) | held | held |
| the renaming choice | exact (17 residues) | held | held |
| every loss value | <= 5e-14, but pLDDT 5e-11 and violation 1.9e-9 | held | held |
| every gradient | <= 4e-14, but pLDDT 5e-11 and the atoms 3.9e-9 | held | held |

The two loose rows are the reference's float32, not a difference of formula: its masks are float32 and its epsilons
vanish into them (FAPE divides by `1e-4 + 40,000`, which is 40,000 in float32; the violation means by `199 + 1e-6`).
The oracle casts the frame masks to float64, which takes FAPE to 4e-16; `find_structural_violations` casts its own
atom mask, so there the gap stays, bounded by the epsilon over the atom count.

Written rather than called, each a transcription: backbone_loss's body (the native side's backbone is a rotation
matrix, folding.py's a quaternion tensor), make_pseudo_beta and the atom14 gathers (TensorFlow in the reference), and
get_alt_atom14's product a coordinate at a time (its `Vecs * array` is a tuple repetition under current JAX).

Speed: on the host, threaded; at 510 residues the whole loss with its gradients is about a second, the side-chain FAPE
and the clash term most of it. It wants the GPU before long crops train in earnest (milestone 4).

### 2026-11-30: the structure module as AF2 trains it

`grad/af2sm.cuh` now makes the side chain on every iteration, as folding.py's FoldIteration does: the angle ResNet on
the iteration's act and its affine before the rotation's stop, every iteration's angles kept (`SmRun::unAll`,
`anglesAll`, [8, L, 14]) and the last's atoms and eight global group frames (`frames`, [L, 8, 12], angstroms).
`smBackward` takes cotangents on all of them; each iteration's ResNet is replayed before its backward, so the
module keeps nothing more than the angles. The fold iteration's dropout (`dropRate`, `dropSeed`): elementwise on
`act + attn` and on the transition's residual sum, each before its LayerNorm, as FoldIteration places it - a counter
hash of the seed and the element, so the replay draws the same mask.

**The rotation's stop is real in DeepMind's code.** `affine.apply_rotation_tensor_fn(jax.lax.stop_gradient)` stops
the quaternion as well as the rotation, and the next iteration rebuilds its rotation from the quaternion, so the
gradient reaches the next iteration through the translation alone - `stopRotGradient`'s semantics exactly. The traj
and the side chain read the affine before the stop.

The checks, all passing:

| | |
|---|---|
| float32 forward against the AF2 port (test59, 59 residues, model_1_ptm; 1BRS, 199, multimer v3) | <= 3.6e-7, unchanged |
| float64 backward against central differences (small random module, every output a cotangent) | 51 tensors <= 1.4e-7; with dropout 0.3, <= 7.7e-7 |
| **DeepMind's StructureModule under `jax.vjp`, float64, model_1_ptm's npz** (`test-af2sm --dump` + `af2sm_oracle.py`) | outputs <= 3.2e-7; d single 8.6e-7, d pair 5.8e-7; every parameter <= 1.4e-6 |
| the same with the stop taken out of the native side | d single 0.71, d pair 0.60: the oracle sees the stop |
| `test-af2model` (the whole model, against JAX) and its f64 gradcheck | unchanged, PASS |

Two parameter gradients are zero in exact arithmetic - the key's bias and the pair bias's bias each add one constant
to every logit of a query's softmax over the keys - so the oracle holds them absolutely, against their weights'
gradient (2.4e-6 and 3.7e-7). The monomer checkpoint fuses k and v (`kv_scalar`, `kv_point_local`) and lays a point
projection out x | y | z across heads; the oracle cuts DeepMind's gradients the way `cpp/featurise/af2_weights.h`
cuts the weights.

`grad/run_gates.sh` runs both oracles (the losses on 1BRS and 5CAJ, the structure module on test59).
