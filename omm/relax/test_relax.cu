// one relax iteration as AlphaFold's _openmm_minimize: a prediction cleaned, restrained (heavy atoms, 10 kcal/mol/A^2),
// minimized at 2.39 kcal/mol/A.   test_relax <pred.pdb> <out.pdb> [seed]
#include "cleanup.h"
#include "minimize.h"
#include <fstream>
#include <iterator>
#include <chrono>
using namespace omm_relax;
int main(int argc, char** argv) {
    std::ifstream f1(argv[1]); std::string pdb((std::istreambuf_iterator<char>(f1)), {});
    auto t0 = std::chrono::steady_clock::now();
    CleanInfo info; Structure c = cleanProtein(readPdb(pdb), argc > 3 ? std::atoi(argv[3]) : 0, info);
    auto t1 = std::chrono::steady_clock::now();
    System S = buildSystem(c);
    std::vector<char> rs(S.n); for (int i = 0; i < S.n; i++) rs[i] = S.heavy[i];
    const double kR = 10 * 4.184 * 100;              // 10 kcal/mol/A^2 in kJ/mol/nm^2
    GpuSystem G; G.setup(S, rs, S.x, kR);
    std::vector<double> x = S.x, f(3 * S.n);
    const double einit = G.evaluate(x.data(), f.data());
    MinimizeStats st; minimize(S, G, x, 2.39 * 4.184 * 10, 0, st);
    const double efinal = G.evaluate(x.data(), f.data());
    auto t2 = std::chrono::steady_clock::now();
    double rmsd = 0; for (int i = 0; i < 3 * S.n; i++) rmsd += (x[i] - S.x[i]) * (x[i] - S.x[i]); rmsd = std::sqrt(rmsd / S.n) * 10;
    { int k = 0; for (auto& ch : c.chains) for (auto& R : ch) for (auto& a : R.atoms) { for (int m = 0; m < 3; m++) a.x[m] = x[3 * k + m]; k++; } }
    std::ofstream(argv[2]) << writePdb(c);
    printf("einit %.2f efinal %.2f kcal/mol, rmsd %.3f A, %d evaluations in %d passes (lbfgs %d), clean %.2f s, minimize %.2f s\n", einit / 4.184, efinal / 4.184, rmsd,
           st.evaluations, st.passes, st.status, std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
}
