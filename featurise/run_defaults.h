// --defaults: the run settings each model's own package folds with, read from each source - where a command sets
// neither, cf-af3 takes these. The recycles are this port's count (passes after the first) except chai-1's, which
// are its passes (recycleFromInit), as chai-lab counts them:
//   alphafold3  run_alphafold.py                    10 recycles (11 passes), 5 samples, 200 steps
//   boltz2      Boltz 2.2.1, `boltz predict`        3 recycling steps (4 passes), 1 sample, 200 steps
//   chai1       chai-lab 0.6.1, run_inference        3 trunk recycles (3 passes), 5 samples, 200 steps
//   protenix2   Protenix, configs_model_type.py's "protenix-v2" and configs_base.py: N_cycle 10 (10 passes:
//               --recycles=9 here), N_sample 5, N_step 200
//   opendde     OpenDDE 1.1.0, model_base.py and inference_demo.sh: N_cycle 10 (10 passes), 5 samples, 200 steps
// A family with nothing recorded is refused, never handed another model's settings
#pragma once
#include <string>

namespace lf {
struct RunDefaults { int recycles, samples, steps; };
inline bool nativeRunSettings(const std::string& dialect, RunDefaults& d) {
  struct Row { const char* name; RunDefaults d; };
  static const Row table[] = { {"alphafold3", {10, 5, 200}}, {"boltz2", {3, 1, 200}}, {"chai1", {3, 5, 200}},
                               {"protenix2", {9, 5, 200}}, {"opendde", {9, 5, 200}} };
  for (const Row& r : table) if (dialect == r.name) { d = r.d; return true; }
  return false;
}
inline const char* nativeRunFamilies() { return "alphafold3, boltz2, chai1, protenix2, opendde"; }
}  // namespace lf
