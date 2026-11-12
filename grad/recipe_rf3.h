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
//   confidence    --stage=confidence (RF3TrainerWithConfidence): every tensor but the confidence head frozen; the trunk
//                 and a 20-step rollout of D samples (--samples, 48) without gradient, the head on each; on each its
//                 own truth symmetry resolution (rf3sym.h: subunits, then residues) and its own losses, weight 1 each
//                 (rf3loss.h: pLDDT 15 A every type, a token's own pairs out; PDE; PAE over RF2's frames - an
//                 atomised token's from rf3_frames.py, frames= on the line; resolved), the samples meaned
// Not here yet: the crop's 5000-atom cap; mirroring and random atomisation (2% each); the chirality feature into the
// denoiser.
#pragma once
#include "recipe_of3.h"
#include "rf3loss.h"
#include "rf3sym.h"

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
  bool confidence = false;
  static constexpr double confWeight = 1.0;   // (confidence_loss.yaml: each term 1, the loss 1)
  bool configure(const std::string& family, bool) {
    if (family != "rosettafold3") { fprintf(stderr, "%s: RF3's recipe trains rosettafold3: --family=rosettafold3\n", prog); return false; }
    if (stage != "structure" && stage != "confidence") { fprintf(stderr, "%s: --stage=%s: structure or confidence\n", prog, stage.c_str()); return false; }
    confidence = stage == "confidence";
    return true;
  }
  bool structureLosses() const { return !confidence; }
  bool rollOut() const { return confidence; }
  int rolloutSamples(int asked) const { return confidence ? std::max(1, asked) : 1; }
  const OptimizerSetup* os = nullptr;
  static bool head(const std::string& nm) { return !nm.compare(0, 11, "confidence."); }
  bool optimizer(const OptimizerSetup& o) {
    os = &o;
    if (!confidence) return true;
    int held = 0;
    for (size_t i = 0; i < o.ps.all.size(); ++i) if (!head(o.ps.all[i]->name)) { o.opt.frozen[i] = 1; ++held; }
    printf("RF3's confidence stage: %d of %zu tensors held, the confidence head's %zu trained\n", held, o.ps.all.size(), o.ps.all.size() - held);
    return true;
  }
  double total(const Losses& L, bool confOn) const {
    return L.diffusion + distWeight * L.distogram + (confOn ? confWeight * (L.plddt + L.pde + L.pae + L.resolved) : 0);
  }
  // (the confidence stage's truth: RF3's subunit, then residue, symmetry resolution on the sample - rf3sym.h)
  void confidenceTruth(Ex&, const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp, Example& e,
                       std::mt19937_64&) const {
    rf3sym::subunits(P, keep, xp, e.xt, e.gm);
    std::vector<char> ex(e.atoms()); for (size_t i = 0; i < ex.size(); ++i) ex[i] = e.predMask[i] > 0;
    rf3sym::residues(rf3sym::groups(P, keep), ex, xp, e.xt, e.gm);
  }
  void confidenceLosses(const Ex&, const Example& e, const of3::Layout& Lay, const g::af3::ConfidenceHead& ch,
                        const std::vector<double>& xp, const g::real* const lg[4], double w, std::vector<double>* const gr[4], Losses& L) const {
    if (ch.PB != 50 || ch.NB != 64 || !lg[3]) { fprintf(stderr, "%s: RF3's confidence head has pLDDT 50, PAE/PDE 64 and resolved bins\n", prog); exit(1); }
    const auto F = rf3::frames(Lay, e.names.data(), e.ligFrames);
    L.plddt = rf3::plddtLoss(Lay, xp, e.xt, e.gm, lg[0], ch.PB, w, gr[0]->data());
    L.pde = rf3::pdeLoss(Lay, xp, e.xt, e.gm, lg[1], ch.NB, w, gr[1]->data());
    L.pae = rf3::paeLoss(F, e.n, xp, e.xt, e.gm, lg[2], ch.NB, w, gr[2]->data());
    L.resolved = rf3::resolvedLoss(Lay, e.gm, lg[3], w, gr[3]->data());
  }
  // --smoke in the confidence stage: the confidence loss down a tenth, every held tensor byte for byte
  double smokeAbove(const Losses& L, double lddtFloor) const { return confidence ? L.total : L.total - DW.lddt * lddtFloor; }
  uint64_t heldBefore = 0;
  uint64_t heldDigest() const {
    uint64_t h = 1469598103934665603ull; std::vector<g::real> w;
    for (auto* p : os->ps.all) {
      if (head(p->name)) continue;
      w.resize(p->n);
      GK(cudaMemcpy(w.data(), p->w, w.size() * sizeof(g::real), cudaMemcpyDeviceToHost));
      const unsigned char* b = (const unsigned char*)w.data();
      for (size_t k = 0; k < w.size() * sizeof(g::real); ++k) h = (h ^ b[k]) * 1099511628211ull;
    }
    return h;
  }
  void smokeStart() { if (confidence) heldBefore = heldDigest(); }
  bool smokeOnTraining() const { return confidence; }
  int smokeEnd(double before, double after) {
    if (!confidence) return -1;
    const bool held = heldDigest() == heldBefore, fell = after < 0.9 * before;
    printf("the confidence loss, the training steps' (the first four's mean, the last four's): %.4f -> %.4f; the held tensors %s\n", before, after,
           held ? "unchanged" : "CHANGED");
    printf("%s\n", held && fell ? "PASS" : !held ? "FAIL: a held tensor moved" : "FAIL: the confidence loss did not fall by a tenth");
    return held && fell ? 0 : 1;
  }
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
    Ex x = Of3Recipe::begin(full, e, Lay, gen, draw); x.confOn = confidence; x.lossAtom.clear(); return x;
  }
  double distogramLoss(const Ex&, const Example& e, const of3::Layout& Lay, const g::real* lg, int bins, double* gd) const {
    return rf3::distogramLoss(Lay, e.xt, e.gm, lg, bins, distWeight, gd);
  }
};
