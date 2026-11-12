// RoseTTAFold3's training recipe (RosettaCommons foundry: models/rf3/configs - trainer/rf3.yaml, datasets/base.yaml,
// datasets/pdb_and_distillation.yaml, model/optimizers/adam.yaml, model/schedulers/af3.yaml; models/rf3/src/rf3 -
// trainers/rf3.py, loss/af3_losses.py; its data pipeline atomworks), for train_core.cuh - grad/train-rf3, rosettafold3's
// parameters. OpenFold3's recipe where RF3's is the same - Adam (0.9, 0.95) at 1.8e-3 after 1000 steps, x0.95 every
// 50,000, no weight decay, the clip at 10, the EMA 0.999; 48 diffusion samples; crop 384; 1-4 cycles; dropout pair
// 0.25, MSA 0.15, the confidence pairformer's 0.25 - and here only where it is not:
//   the losses    4 x (w(sigma) mse + smooth LDDT) - smooth LDDT's pairs RF3's (rf3Lddt: a token's own out, the lower
//                 token's type, |d - d^ + 1e-6|) - and 0.03 x its 65-class distogram (rf3loss.h); NO bond loss
//   the stages    two trainers, not AF3's four: structure (RF3Trainer: the diffusion and distogram losses, no rollout
//                 and NO truth permutation - training_step goes straight from the forward to the loss) and confidence
//                 (RF3TrainerWithConfidence: every tensor but the confidence head frozen)
//   the noise     an unresolved atom placed on its token's representative atom, a token with none resolved on its
//                 chain's nearest resolved token's (noisedUnresolved 3, the core's rf3Start), then noised with the rest
//   the trunk     every cycle's MSA its own uniform 1024 rows, the query first (featurize_msa_like_af3,
//                 uniformly_select_rows); the paired flag a whole row of the paired block's (RF3's residue_is_paired
//                 is a chain's own in a paired row - the same on the query and a fully paired row); no conditioning
//                 dropped; one recycle count a step, every rank's (recycling.py's shared schedule)
//   the data      pdb 0.5, AF2 monomer distillation 0.46 (set=monomer), nucleic-acid complex distillation 0.02
//                 (set=nacomplex), disorder distillation 0.02 (set=disordered); a crop centred on a line's preferred
//                 interface wholly spatial, on a preferred chain 1/3 contiguous 2/3 spatial, a distillation line's
//                 0.25 / 0.75; no templates (its template embedder takes a noisy ground-truth distogram, whose
//                 per-token probability its training configs leave at 0)
// Not here yet: its confidence stage's own losses and symmetry resolution; the crop's 5000-atom cap; mirroring and
// random atomisation (2% each); the chirality feature into the denoiser.
#pragma once
#include "recipe_of3.h"
#include "rf3loss.h"

struct Rf3Recipe : Of3Recipe {
  static constexpr const char* prog = "train-rf3";
  static constexpr const char* defaultFamily = "rosettafold3";
  Rf3Recipe() {
    stage = "structure"; batch = 1;   // (dataloader batch_size 1 a GPU, no accumulation: the global batch the ranks)
    rf3Lddt = true; DW.rf3Lddt = true; DW.bond = 0; noisedUnresolved = 3;
    conditioningProb = 1; confidenceEmbProb = 1; clipAfterMean = true; cyclesPerStep = true;
  }
  bool arg(const char* a) {
    if (!strncmp(a, "--stage=", 8)) { stage = a + 8; return true; }
    return false;
  }
  bool configure(const std::string& family, bool) {
    if (family != "rosettafold3") { fprintf(stderr, "%s: RF3's recipe trains rosettafold3: --family=rosettafold3\n", prog); return false; }
    if (stage == "confidence") { fprintf(stderr, "%s: --stage=confidence: RF3's confidence stage is not ported yet\n", prog); return false; }
    if (stage != "structure") { fprintf(stderr, "%s: --stage=%s: structure or confidence\n", prog, stage.c_str()); return false; }
    return true;
  }
  bool structureLosses() const { return true; }
  bool rollOut() const { return false; }
  bool optimizer(const OptimizerSetup&) { return true; }
  double setWeight(const std::string& set) const {
    return set == "pdb" ? 0.5 : set == "monomer" ? 0.46 : set == "nacomplex" ? 0.02 : set == "disordered" ? 0.02 : 0;
  }
  bool inOrder(const std::string&) const { return false; }   // (distillation sets sampled uniformly)
  bool chainCrop(const Example&) const { return false; }
  std::vector<int> cropTokens(const Example& base, const of3::Layout& L, int budget, std::mt19937_64& gen, std::string& strategy) const {
    CropWeights cw{1.0 / 3, 2.0 / 3, 0.0};
    if (base.set != "pdb") cw = CropWeights{0.25, 0.75, 0.0};
    else if (base.preferred.size() == 2) cw = CropWeights{0.0, 0.0, 1.0};
    return ::cropTokens(base, L, budget, cw, gen, strategy);
  }
  void msaStep(Example&, std::mt19937_64&) const {}
  static constexpr bool pairedFlags = true;
  int msaRows(const Example& e) const { return std::min(1024, e.P); }
  std::vector<int> cycleRows(const Example& e, std::mt19937_64& gen, int S) const {
    std::vector<int> p(e.P); for (int i = 0; i < e.P; ++i) p[i] = i;
    if (e.P > 1) std::shuffle(p.begin() + 1, p.end(), gen);
    p.resize(std::min(S, e.P)); return p;
  }
  std::vector<int> templateDraw(int, int, std::mt19937_64&) const { return {}; }
  Ex begin(const Example& full, const Example& e, const of3::Layout& Lay, std::mt19937_64& gen, bool draw) const {
    Ex x = Of3Recipe::begin(full, e, Lay, gen, draw); x.confOn = false; x.lossAtom.clear(); return x;
  }
  double distogramLoss(const Ex&, const Example& e, const of3::Layout& Lay, const g::real* lg, int bins, double* gd) const {
    return rf3::distogramLoss(Lay, e.xt, e.gm, lg, bins, distWeight, gd);
  }
};
