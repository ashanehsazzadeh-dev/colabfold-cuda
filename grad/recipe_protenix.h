// Protenix's training recipe (bytedance/Protenix: runner/train.py, protenix/model/protenix.py's main_train_loop,
// configs/configs_base.py, train_demo.sh), for train_core.cuh - grad/train-protenix, protenix2's parameters (Protenix-v2,
// configs_model_type.py's "protenix-v2"). OpenFold3's recipe where Protenix's is the same, and here only where it
// is not:
//   the losses    OpenFold3's (of3loss.h) - held to Protenix's own loss functions by protenix_loss_reference.py:
//                 the diffusion terms to 1.8e-8 (Protenix aligns in float32), the heads to 1e-11 - at Protenix's base
//                 weights: 4 (w(t) mse + smooth LDDT), 0.03 distogram, 1e-4 pLDDT, PDE and resolved, PAE and the bond
//                 term ZERO (alpha_pae 0, alpha_bond 0); the confidence terms on any example whose resolution is
//                 0.1-4.0 A, whatever its set. Its fine-tuning stages (--stage=, below) turn the bond term on - its
//                 own, over the covalent ligand-polymer bonds (pxloss.h) - and in the last the PAE
//   the crop      Protenix's (protenixcrop.h, CropData): around the sampled chain or interface (the example's
//                 preferred=, else every chain), contiguous / spatial / spatial-interface 0.2 / 0.4 / 0.4, ligands
//                 kept whole, metal ions out of a contiguous crop; no chain crop
//   the truth     Protenix's own chain and atom permutation against the mini-rollout (protenixperm.h, 16 of 16 cases
//                 exact against permutation.py)
//   the trunk     1 + U{0..9} cycles (N_cycle 10, drawn U{1..N_cycle}); the confidence head's pairformer undropped
//                 (pairformer_dropout 0)
//   the update    64 diffusion samples (protenix-v2's diffusion_batch_size), max lr 1e-3 after 2,000 warmup steps
//                 (train_demo.sh), Adam (0.9, 0.95), the gradient clipped at 10, the EMA 0.999
// Not emulated: Adam's weight_decay 1e-8 (coupled L2, use_adamw false - a hundred-millionth of each weight a step);
// the scheduler's first decay one step later (Protenix decays at step 50,000 itself, OpenFold3's from 50,001).
#pragma once
#include "recipe_of3.h"
#include "protenixcrop.h"
#include "protenixperm.h"
#include "pxloss.h"

struct ProtenixRecipe : Of3Recipe {
  static constexpr const char* prog = "train-protenix";
  static constexpr const char* defaultFamily = "protenix2";
  const char* wants = "protenix2";   // (the family it trains; Mol-1's recipe, a Protenix fork, sets its own)
  const char* who = prog;
  // (train.py: the loss averaged over the step's examples and ranks, its gradient clipped once - every head in the
  // graph, so a zeroed head still steps; the recycle count from RandomState(current_step))
  ProtenixRecipe() { batch = 1; valCycles = 10; samples = 64; maxRecycles = 9; warmup = 2000; maxLr = 1e-3; confidenceDropout = 0; clipAfterMean = true; cyclesPerStep = true;
    conditioningProb = 1; confidenceEmbProb = 1; noisedUnresolved = 1;
    conformerPool = false; }   // (ccd.py: one cached conformer a component, rotated and moved each featurisation)   // (condition_ / confidence_embedding_drop_rate 0)

  // the stages (docs/training_inference_instructions.md's table; configs_base.py's loss weights): --stage=initial (the
  // base training), finetune1 / finetune2 (crop 640 / 768, 32 diffusion samples, the bond loss on at alpha_diffusion x
  // alpha_bond = 4 and smooth LDDT off) and finetune3 (train_confidence_only: crop 768, the confidence head alone
  // trained - every other tensor held, the trunk in eval, no diffusion or distogram loss - and the PAE term on, alpha_pae 1).
  // The table gives no other change (learning rate, warmup, cycles): those stay the base's, --lr and the rest to override
  double bondWeight = 0;       // (alpha_diffusion * alpha_bond: Protenix's own bond loss, pxloss.h)
  bool paeOn = false;          // (alpha_pae)
  bool arg(const char* a) {
    if (!strncmp(a, "--stage=", 8)) { stage = a + 8; return true; }
    return false;
  }
  bool configure(const std::string& family, bool) {
    if (family != wants) { fprintf(stderr, "%s: this recipe trains %s: --family=%s\n", who, wants, wants); return false; }
    if (stage == "initial") return true;
    if (stage != "finetune1" && stage != "finetune2" && stage != "finetune3") {
      fprintf(stderr, "%s: --stage=%s: initial, finetune1, finetune2 or finetune3\n", prog, stage.c_str()); return false;
    }
    crop = stage == "finetune1" ? 640 : 768;
    if (stage != "finetune3") { samples = 32; DW.lddt = 0; bondWeight = 4; }
    else { paeOn = true; trunkEval = true; }
    return true;
  }
  // (alpha_diffusion 4 x alpha_bond over the structure's covalent ligand-polymer bonds, each sample's weighted by its
  // noise level and the samples meaned - on top of OpenFold3's terms, whose own bond term stays off)
  void diffusionLoss(const Ex& x, const Example& e, const of3::Layout& Lay, const std::vector<double>& xp, double sigma,
                     std::vector<double>& dx, int nSamples, const std::function<double(double, std::vector<double>*)>& smooth,
                     Losses& L) const {
    Of3Recipe::diffusionLoss(x, e, Lay, xp, sigma, dx, nSamples, smooth, L);
    if (bondWeight == 0 || e.atomBonds.empty()) return;
    const auto b = px::loss(e.atomBonds, xp, e.xt, e.gm, sigma, DW.sigmaData, bondWeight / nSamples, &dx);
    L.bond += b.mean / nSamples; L.diffusion += bondWeight * b.weighted / nSamples;
  }
  // the MSA (pairformer.py MSAModule.forward, model/utils.py sample_msa_feature_dict_random_without_replacement): every
  // cycle k ~ U{1..N} of the N rows, a random permutation's first k (the query among them, or not), at most 16384
  // (sample_cutoff); nothing before the cycles; validation 10 cycles (N_cycle)
  int msaRows(const Example& e) const { return std::min(16384, e.P); }
  void msaStep(Example&, std::mt19937_64&) const {}
  std::vector<int> cycleRows(const Example& e, std::mt19937_64& gen, int S) const {
    const int k = std::uniform_int_distribution<int>(std::min(1, e.P), e.P)(gen);
    std::vector<int> p(e.P); for (int i = 0; i < e.P; ++i) p[i] = i;
    std::shuffle(p.begin(), p.end(), gen);
    p.resize(std::min(k, S)); return p;
  }
  // the templates (template_featurizer.py): the hits shuffled, the first four kept (the release-date filter is the
  // example builder's), template_dropout_rate 0 - so every chain min(4, l) of its l, in random order
  std::vector<int> templateDraw(int l, int, std::mt19937_64& gen) const {
    std::vector<int> p(l); for (int i = 0; i < l; ++i) p[i] = i;
    std::shuffle(p.begin(), p.end(), gen); if (l > 4) p.resize(4); return p;
  }
  // the data (dataset.py, configs_data.py): no mixture across sets here (its training command names weightedPDB
  // alone); a chain or interface's weight divided by its copies in the assembly, and none involving an ion sampled
  double setWeight(const std::string&) const { return -1; }
  double lineWeight(const Example& e) const { return e.ion ? 0 : e.weight / e.copies; }
  bool chainCrop(const Example&) const { return false; }
  std::vector<int> cropTokens(const Example& base, const of3::Layout& L, int budget, std::mt19937_64& gen, std::string& strategy) const {
    std::vector<int> centre(base.n);
    for (int t = 0; t < base.n; ++t) centre[t] = L.atomized[t] ? L.start[t] : L.lddtRep[t];
    const auto tok = pxcrop::tokens(base.n, base.dense, base.asym.data(), centre, L.exists, base.uid.data(), base.xt, base.gm);
    // (the reference chains: the example's preferred chain or interface, by pxcrop::tokens's numbering; else every one)
    std::vector<int> ref;
    for (int t = 0; t < base.n; ++t) {
      const bool want = base.preferred.empty() || std::count(base.preferred.begin(), base.preferred.end(), base.asym[t]);
      if (want && !std::count(ref.begin(), ref.end(), tok[t].chain)) ref.push_back(tok[t].chain);
    }
    pxcrop::Draws D;
    D.choice = [&](const std::vector<double>& w) {
      double s = 0; for (double v : w) s += v;
      double r = std::uniform_real_distribution<double>(0, s)(gen);
      for (size_t i = 0; i < w.size(); ++i) { if (r < w[i]) return (int)i; r -= w[i]; }
      return (int)w.size() - 1;
    };
    D.randint = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi - 1)(gen); };
    D.randperm = [&](int m) { std::vector<int> p(m); for (int i = 0; i < m; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), gen); return p; };
    pxcrop::Crop C;
    try { C = pxcrop::crop(tok, budget, ref, D); }
    catch (const std::exception& x) { fprintf(stderr, "%s: %s: Protenix's crop: %s\n", prog, base.input.c_str(), x.what()); exit(1); }
    if (C.keep.empty()) { fprintf(stderr, "%s: %s: Protenix's crop kept no token\n", prog, base.input.c_str()); exit(1); }
    strategy = C.method;
    lastSpatial = C.method != "ContiguousCropping";
    return C.keep;
  }
  // (the crop's kind reaches the truth's permutation: a spatial crop's truth drops the molecules it does not hold)
  mutable bool lastSpatial = false;
  struct Ex : Of3Recipe::Ex { bool spatial = false; };
  void upload(Ex&, Dev&) const {}
  Ex begin(const Example& full, const Example&, const of3::Layout&, std::mt19937_64&, bool) const {
    Ex x; x.confOn = full.resolution >= 0.1 && full.resolution <= 4.0; x.spatial = lastSpatial; lastSpatial = false; return x;
  }
  // the truth's permutation (permutation.py permute_label_to_match_mini_rollout): Protenix's chain permutation -
  // anchor, candidates aligned and matched greedily, the best by mean per-molecule RMSD, reverted unless better - then
  // its atom permutation (protenixperm.h, held to Protenix's own by protenix_perm_oracle.py); in place, every loss
  // after it reading the permuted truth
  void confidenceTruth(Ex& x, const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp, Example& e,
                       std::mt19937_64& gen) const {
    pxperm::permuteTruth(P, keep, xp, e.xt, e.gm, gen, x.spatial, nullptr);
  }
  // (alpha_pae 0 but in finetune3, where it is 1: otherwise no PAE term, its gradient none)
  void confidenceLosses(const Ex&, const Example& e, const of3::Layout& Lay, const g::af3::ConfidenceHead& ch,
                        const std::vector<double>& xp, const g::real* const lg[4], double w, std::vector<double>* const gr[4], Losses& L) const {
    L.plddt = of3::plddtLoss(Lay, xp, e.xt, e.gm, lg[0], ch.PB, w, gr[0]->data());
    L.pde = of3::pdeLoss(Lay, xp, e.xt, e.gm, lg[1], ch.NB, w, gr[1]->data());
    // (its own PAE: the frames fixed by the input, pxloss.h - not OpenFold3's)
    L.pae = paeOn ? px::paeLoss(px::frames(Lay, e.names.data(), e.refPos.data(), e.refMask.data(), e.uid.data()), e.n, xp, e.xt, e.gm,
                                lg[2], ch.NB, w, gr[2]->data()) : 0;
    if (lg[3]) L.resolved = of3::resolvedLoss(Lay, e.gm, lg[3], w, gr[3]->data());
  }
};
