// The AF3 lineage's dropout masks (af3.cuh drop3): OpenFold's - rowwise a draw per (j, channel) shared over i,
// columnwise a draw per (i, channel) shared over j - and Boltz-2's (lines: layers/dropout.py get_dropout_mask, a draw a
// row i shared over j and every channel, or a column j's) - each mask's shape asserted on a tensor of ones, its kept
// fraction near 1 - rate, and two seeds two masks.
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-droplines grad/test_droplines.cu -lcublas -lcublasLt -ldl -lcurand
#include <cmath>
#include <cstdio>
#include <vector>
#include "af3.cuh"
using namespace grad;

int main() {
  init();
  const int A = 400, B = 360, C = 8; const size_t n = (size_t)A * B * C; const float rate = 0.25f;
  real* x; GK(cudaMalloc(&x, n * sizeof(real)));
  auto run = [&](bool perRow, bool lines, unsigned long long seed) {
    std::vector<real> h(n, 1); GK(cudaMemcpy(x, h.data(), n * sizeof(real), cudaMemcpyHostToDevice));
    af3::drop3(x, A, B, C, perRow, rate, seed, 1, lines);
    GK(cudaMemcpy(h.data(), x, n * sizeof(real), cudaMemcpyDeviceToHost));
    return h;
  };
  bool ok = true;
  // varies(h, f): whether the mask differs between two elements f maps to the same key
  auto check = [&](const char* what, bool perRow, bool lines, auto key) {
    const auto h = run(perRow, lines, 7), h2 = run(perRow, lines, 8);
    std::vector<double> first(n, -1); size_t kept = 0; bool shape = true, differ = false;
    for (int a = 0; a < A; ++a) for (int b = 0; b < B; ++b) for (int c = 0; c < C; ++c) {
      const size_t i = ((size_t)a * B + b) * C + c, k = key(a, b, c);
      if (first[k] < 0) first[k] = h[i]; else shape = shape && first[k] == h[i];
      kept += h[i] != 0; differ = differ || h[i] != h2[i];
    }
    // (the kept fraction within 4 standard deviations of 1 - rate, over the mask's independent draws)
    const double frac = (double)kept / n, draws = (double)(lines ? (perRow ? A : B) : (size_t)(perRow ? B : A) * C);
    const bool good = shape && differ && std::fabs(frac - (1 - rate)) < 4 * std::sqrt(rate * (1 - rate) / draws);
    printf("  %-28s one draw a %-14s kept %.3f, a second seed a second mask: %s  %s\n", what,
           lines ? (perRow ? "row i" : "column j") : (perRow ? "(j, channel)" : "(i, channel)"), frac, differ ? "yes" : "NO", good ? "ok" : "FAIL");
    ok = ok && good;
  };
  check("OpenFold rowwise", true, false, [&](int, int b, int c) { return (size_t)b * C + c; });
  check("OpenFold columnwise", false, false, [&](int a, int, int c) { return (size_t)a * C + c; });
  check("Boltz-2 rowwise (lines)", true, true, [&](int a, int, int) { return (size_t)a; });
  check("Boltz-2 columnwise (lines)", false, true, [&](int, int b, int) { return (size_t)b; });
  printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
