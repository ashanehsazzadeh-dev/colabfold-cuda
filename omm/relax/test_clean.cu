// omm's cleaning against AlphaFold's: a prediction cleaned (OXT, hydrogens) and written as PDB.   test_clean <pred.pdb> <out.pdb> [seed]
#include "cleanup.h"
#include <fstream>
#include <iterator>
#include <chrono>
using namespace omm_relax;
int main(int argc, char** argv) {
    std::ifstream f1(argv[1]); std::string pdb((std::istreambuf_iterator<char>(f1)), {});
    CleanInfo info; auto t0 = std::chrono::steady_clock::now();
    Structure c = cleanProtein(readPdb(pdb), argc > 3 ? std::atoi(argv[3]) : 0, info);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ofstream(argv[2]) << writePdb(c);
    std::string his; for (auto& h : info.histidines) his += h + " ";
    printf("OXT %d, hydrogens %d, disulfides %d, chains removed %d, HIS: %s(%.2f s)\n", info.oxt, info.hydrogens, info.disulfides, info.removedChains, his.c_str(), dt);
    System S = buildSystem(c);
    std::vector<char> rs(S.n); for (int i = 0; i < S.n; i++) rs[i] = S.heavy[i];
    std::vector<double> f(3 * S.n); Energies E = energyHost(S, S.x.data(), f.data(), rs, S.x, 4184.0);
    printf("bond %.2f angle %.2f torsion %.2f nonbonded %.2f kJ/mol (total %.2f kcal/mol)\n", E.bond, E.angle, E.torsion, E.nonbonded, E.total() / 4.184);
}
