// omm's relax force field against OpenMM's: the System built from a cleaned PDB, its terms counted and its energies and
// forces (host, double) held to af2_terms.py's JSON.   test_ff <clean.pdb> <clean.json>
#include "relax.h"
#include <fstream>
#include <iterator>
using namespace omm_relax;
static double jnum(const std::string& j, const std::string& key) { size_t p = j.find("\"" + key + "\""); if (p == std::string::npos) return NAN; p = j.find(':', p); return std::atof(j.c_str() + p + 1); }
int main(int argc, char** argv) {
    std::ifstream f1(argv[1]), f2(argv[2]); std::string pdb((std::istreambuf_iterator<char>(f1)), {}), js((std::istreambuf_iterator<char>(f2)), {});
    System S = buildSystem(readPdb(pdb));
    printf("atoms %d (%g)  bonds %zu (%g)  constraints %zu (%g)  angles %zu (%g)  torsions %zu (%g)  exceptions %zu (%g)\n", S.n, jnum(js, "n_atoms"),
           S.bonds.size(), jnum(js, "n_bonds"), S.cons.size(), jnum(js, "n_constraints"), S.angles.size(), jnum(js, "n_angles"), S.torsions.size(), jnum(js, "n_torsions"), S.exceptions.size(), jnum(js, "n_exceptions"));
    std::vector<char> rs(S.n); for (int i = 0; i < S.n; i++) rs[i] = S.heavy[i];
    std::vector<double> fo(3 * S.n);
    Energies E = energyHost(S, S.x.data(), fo.data(), rs, S.x, 4184.0);
    printf("bond %.4f (%.4f)  angle %.4f (%.4f)  torsion %.4f (%.4f)  nonbonded %.4f (%.4f)\n", E.bond, jnum(js, "HarmonicBondForce"), E.angle, jnum(js, "HarmonicAngleForce"),
           E.torsion, jnum(js, "PeriodicTorsionForce"), E.nonbonded, jnum(js, "NonbondedForce"));
    // forces: the JSON's "forces": [[x,y,z],...]
    size_t p = js.find("\"forces\""); p = js.find('[', p) + 1; double s1 = 0, s2 = 0, worst = 0; int wi = -1;
    for (int i = 0; i < S.n; i++) { p = js.find('[', p) + 1; double r[3]; for (int m = 0; m < 3; m++) { r[m] = std::strtod(js.c_str() + p, nullptr); p = js.find_first_of(",]", p) + 1; }
        double d2 = 0; for (int m = 0; m < 3; m++) { const double d = fo[3 * i + m] - r[m]; d2 += d * d; s2 += r[m] * r[m]; } s1 += d2; if (d2 > worst) { worst = d2; wi = i; } }
    printf("forces rel RMS %.3e, worst atom %d (%s) |df| %.3g\n", std::sqrt(s1 / s2), wi, wi >= 0 ? S.names[wi].c_str() : "", std::sqrt(worst));
}
