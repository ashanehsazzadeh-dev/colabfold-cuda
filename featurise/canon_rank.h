// RDKit's CanonicalRankAtoms without RDKit: LocalFold's shared/chem/rdkit-view.js (the molecule RDKit builds from a
// SMILES - its perceived aromaticity, the chiral tags its legacy stereo perception keeps, its E/Z labels, its ring
// counts, AddHs) and shared/chem/canon-rank.js (Canon::rankMolAtoms, GraphMol/new_canon.h/.cpp of RDKit Release
// 2026_03_6, BSD), line for line. Boltz-2, IntelliFold-2, ESMFold2 and BioEmu2 name a SMILES ligand's heavy atoms
// SYMBOL + (rank + 1) over Chem.AddHs(Chem.MolFromSmiles(smiles)), and the names are a model input.
// Held to RDKit by LocalFold's tools/check-canon-rank.mjs, and to the JavaScript by its --native=<chem-probe> arm.
// Included by chem.h (its Graph, parseSmiles, smallestRings and writtenNeighbourOrder), before smilesComponent.
#pragma once
#include <cstring>
#include <deque>
#include "chem.h"

namespace lf::chem {
namespace canon {

// RDKit's periodic table (atomic_data.cpp), by atomic number 0..118
static const int DEFAULT_VALENCE[] = {-1, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 3, 2, 1, 0, 1, 2, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, 3, 2, 3, 2, 1, 0, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, 2, 1, 0, 1, 2, -1,
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
  -1, -1, -1, -1, -1, -1, -1};
static const int OUTER_ELECTRONS[] = {0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2,
  3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
  2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5,
  6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
  13, 14, 15, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
static const int COMMON_ISOTOPE[] = {0, 1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32,
  35, 40, 39, 40, 45, 48, 51, 52, 55, 56, 59, 58, 63, 64, 69, 74, 75, 80, 79, 84, 85,
  88, 89, 90, 93, 98, 97, 102, 103, 106, 107, 114, 115, 120, 121, 130, 127, 132, 133,
  138, 139, 140, 141, 142, 145, 152, 153, 158, 159, 164, 165, 166, 169, 174, 175, 180,
  181, 184, 187, 192, 193, 195, 197, 202, 205, 208, 209, 209, 210, 222, 223, 226, 227,
  232, 231, 238, 236, 238, 241, 243, 247, 249, 252, 257, 258, 259, 262, 267, 268, 271,
  270, 269, 278, 281, 281, 285, 284, 289, 288, 293, 292, 294};
inline int tableAt(const int* table, int size, int z) { return z >= 0 && z < size ? table[z] : -1; }
inline int defaultValence(int z) { return tableAt(DEFAULT_VALENCE, 119, z); }
inline int outerElectrons(int z) { return tableAt(OUTER_ELECTRONS, 119, z); }
inline int commonIsotope(int z) { return tableAt(COMMON_ISOTOPE, 119, z); }

enum { SINGLE = 1, DOUBLE = 2, TRIPLE = 3, AROMATIC = 12 };
enum { STEREONONE = 0, STEREOANY = 1, STEREOZ = 2, STEREOE = 3 };
enum { CHI_UNSPECIFIED = 0, CHI_CW = 1, CHI_CCW = 2 };

// countSwapsToInterconvert(ref, probe) (RDGeneral/utils.h)
inline int countSwaps(const std::vector<int>& ref, std::vector<int> probe) {
  int swaps = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (probe[i] != ref[i]) {
      size_t j = i;
      while (j < probe.size() && probe[j] != ref[i]) ++j;
      if (j == probe.size()) throw std::runtime_error("countSwaps: could not find probe element");
      std::swap(probe[i], probe[j]);
      ++swaps;
    }
  }
  return swaps;
}

struct RAtom {
  int element = 0, isotope = 0, charge = 0, map = 0, hs = 0, explicitHs = 0, tag = CHI_UNSPECIFIED, rings = 0;
  bool aromatic = false;
};
struct RBond {
  int ours = -1, a = 0, b = 0;
  double order = 0;
  int type = 0;
  bool aromatic = false;
  int stereo = STEREONONE;
};
struct RMolecule {
  std::vector<RAtom> atoms;
  std::vector<RBond> bonds;
  std::vector<std::vector<int>> atomBonds;
  std::vector<std::vector<int>> rings, bondRings;
  std::vector<int> bondRingCount, bondMinRing, rdOf;
  int other(int bond, int atom) const { return bonds[bond].a == atom ? bonds[bond].b : bonds[bond].a; }
  bool inRingOfSize(int atom, int size) const {
    for (auto& r : rings) if ((int)r.size() == size && std::find(r.begin(), r.end(), atom) != r.end()) return true;
    return false;
  }
};

// a stable insertion sort (libstdc++'s std::sort below 17 elements), `less(value, earlier)` moving value forward
template <typename T, typename Less>
inline void stableInsertion(std::vector<T>& list, Less less) {
  for (size_t i = 1; i < list.size(); ++i) {
    T value = list[i];
    size_t j = i;
    while (j > 0 && less(value, list[j - 1])) { list[j] = list[j - 1]; --j; }
    list[j] = value;
  }
}

// ---------------------------------------------------------------- Aromaticity.cpp
enum { VACANT = 0, ONE = 1, TWO = 2, ONE_OR_TWO = 3, ANY = 4, NONE = 5 };

inline bool moreElectroNegative(int z1, int z2) {
  int ne1 = outerElectrons(z1), ne2 = outerElectrons(z2);
  if (ne1 > ne2) return true;
  if (ne1 == ne2 && z1 < z2) return true;
  return false;
}

inline void perceiveAromaticity(RMolecule& m) {
  auto& atoms = m.atoms;
  auto& bonds = m.bonds;
  auto& atomBonds = m.atomBonds;
  auto degree = [&](int i) { return (int)atomBonds[i].size(); };
  auto sumOrders = [&](int i) { double t = 0; for (int b : atomBonds[i]) t += bonds[b].order; return t; };
  auto explicitValence = [&](int i) { return sumOrders(i) + atoms[i].explicitHs; };
  auto incidentNonCyclicMultiple = [&](int i) {
    for (int b : atomBonds[i]) if (m.bondRingCount[b] == 0 && bonds[b].order >= 2) return m.other(b, i);
    return -1;
  };
  auto incidentCyclicMultiple = [&](int i) {
    for (int b : atomBonds[i]) if (m.bondRingCount[b] > 0 && bonds[b].order >= 2) return true;
    return false;
  };
  auto incidentMultiple = [&](int i) { return sumOrders(i) != degree(i); };
  auto countAtomElec = [&](int i) {
    int z = atoms[i].element;
    int dv = defaultValence(z);
    if (dv <= 1) return -1;
    int deg = degree(i) + atoms[i].hs;
    if (deg > 3) return -1;
    int nlp = outerElectrons(z) - dv;
    nlp = std::max(nlp - atoms[i].charge, 0);
    int res = (dv - deg) + nlp;
    if (res > 1) {
      double unsaturations = explicitValence(i) - degree(i);
      if (unsaturations > 1) res = 1;
    }
    return res;
  };
  auto donorType = [&](int i) {
    int nelec = countAtomElec(i);
    if (nelec < 0) return (int)NONE;
    if (nelec == 0) {
      if (incidentNonCyclicMultiple(i) >= 0) return (int)VACANT;
      if (incidentCyclicMultiple(i)) return (int)ONE;
      return (int)NONE;
    }
    if (nelec == 1) {
      int who = incidentNonCyclicMultiple(i);
      if (who >= 0) return moreElectroNegative(atoms[who].element, atoms[i].element) ? (int)VACANT : (int)ONE;
      if (incidentMultiple(i)) return (int)ONE;
      if (atoms[i].charge == 1) return (int)VACANT;
      return (int)NONE;
    }
    int who = incidentNonCyclicMultiple(i);
    if (who >= 0 && moreElectroNegative(atoms[who].element, atoms[i].element)) --nelec;
    return nelec % 2 == 1 ? (int)ONE : (int)TWO;
  };
  auto candidate = [&](int i, int edon) {
    int z = atoms[i].element;
    if (z > 18 && z != 34 && z != 52) return false;
    if (edon == NONE) return false;
    int dv = defaultValence(z);
    double totalValence = sumOrders(i) + atoms[i].hs;
    if (dv > 0 && totalValence > defaultValence(z - atoms[i].charge)) return false;
    double unsaturations = explicitValence(i) - degree(i);
    if (unsaturations > 1) {
      int multiple = 0;
      for (int b : atomBonds[i]) {
        if (bonds[b].type == DOUBLE || bonds[b].type == TRIPLE) ++multiple;
        if (multiple > 1) break;
      }
      if (multiple > 1) return false;
    }
    return true;
  };

  int natoms = (int)atoms.size();
  std::vector<char> acands(natoms, 0), aseen(natoms, 0);
  std::vector<int> edon(natoms, NONE);
  std::vector<std::vector<int>> cRings, cBondRings;
  for (size_t r = 0; r < m.rings.size(); ++r) {
    const auto& ring = m.rings[r];
    bool allAromatic = true;
    for (int i : ring) {
      if (aseen[i]) { if (!acands[i]) allAromatic = false; continue; }
      aseen[i] = 1;
      int type = donorType(i);
      if (type == TWO && ring.size() >= 9) {
        int z = atoms[i].element;
        bool multiple = false;
        for (int b : atomBonds[i]) if (bonds[b].type == DOUBLE || bonds[b].type == TRIPLE) multiple = true;
        if ((z == 8 || z == 16) && degree(i) == 2 && atoms[i].charge == 0 && !multiple) type = NONE;
      }
      edon[i] = type;
      acands[i] = candidate(i, type);
      if (!acands[i]) allAromatic = false;
    }
    if (allAromatic) { cRings.push_back(ring); cBondRings.push_back(m.bondRings[r]); }
  }

  int nc = (int)cBondRings.size();
  std::vector<std::vector<int>> neighMap(nc);
  for (int i = 0; i < nc; ++i) {
    if (cBondRings[i].size() > 24) continue;
    for (int j = i + 1; j < nc; ++j) {
      if (cBondRings[j].size() > 24) continue;
      int shared = 0;
      for (int b : cBondRings[i]) if (std::find(cBondRings[j].begin(), cBondRings[j].end(), b) != cBondRings[j].end()) ++shared;
      if (shared > 0 && shared <= 1) { neighMap[i].push_back(j); neighMap[j].push_back(i); }
    }
  }
  std::function<void(int, std::vector<int>&, std::vector<char>&)> pickFused = [&](int curr, std::vector<int>& res, std::vector<char>& done) {
    done[curr] = 1;
    res.push_back(curr);
    for (int neigh : neighMap[curr]) if (!done[neigh]) pickFused(neigh, res, done);
  };
  auto checkFused = [&](const std::vector<int>& rids) {
    std::vector<char> done(neighMap.size(), 0);
    for (size_t r = 0; r < neighMap.size(); ++r) if (std::find(rids.begin(), rids.end(), (int)r) == rids.end()) done[r] = 1;
    std::vector<int> fused;
    pickFused(rids[0], fused, done);
    return fused.size() == rids.size();
  };
  auto applyHuckel = [&](const std::vector<int>& ring) {
    int rlw = 0, rup = 0, anyCount = 0;
    for (int i : ring) {
      int type = edon[i];
      if (type == ANY) { if (++anyCount > 1) return false; }
      int lw = 0, up = 0;
      if (type == ANY || type == ONE_OR_TWO) { lw = 1; up = 2; }
      else if (type == ONE) { lw = 1; up = 1; }
      else if (type == TWO) { lw = 2; up = 2; }
      rlw += lw; rup += up;
    }
    if (rup >= 6) {
      for (int rie = rlw; rie <= rup; ++rie) if ((rie - 2) % 4 == 0) return true;
      return false;
    }
    return rup == 2;
  };
  auto markAromatic = [&](const std::vector<int>& ringIds, std::set<int>& doneBonds) {
    std::map<int, int> count;
    for (int r : ringIds) for (int b : cBondRings[r]) ++count[b];
    for (auto& [b, c] : count) {
      if (c != 1) continue;
      bonds[b].aromatic = true;
      if (bonds[b].type == SINGLE || bonds[b].type == DOUBLE) {
        bonds[b].type = AROMATIC;
        atoms[bonds[b].a].aromatic = true;
        atoms[bonds[b].b].aromatic = true;
      }
      doneBonds.insert(b);
    }
  };
  auto nextCombination = [](std::vector<int>& comb, int tot) {
    int nelem = (int)comb.size();
    int celem = nelem - 1;
    while (comb[celem] == tot - nelem + celem) {
      --celem;
      if (celem < 0) return -1;
    }
    comb[celem] += 1;
    for (int i = celem + 1; i < nelem; ++i) comb[i] = comb[i - 1] + 1;
    return celem;
  };
  auto applyHuckelToFused = [&](const std::vector<int>& fused) {
    int nrings = (int)fused.size();
    std::set<int> fusedBonds;
    for (int r : fused) for (int b : cBondRings[r]) fusedBonds.insert(b);
    size_t nRingBonds = fusedBonds.size();
    std::set<int> doneBonds;
    int pos = -1, curSize = 0;
    std::vector<int> comb;
    for (;;) {
      if (pos == -1) {
        ++curSize;
        if (curSize > std::min(nrings, 6) || doneBonds.size() >= nRingBonds) break;
        comb.resize(curSize);
        for (int k = 0; k < curSize; ++k) comb[k] = k;
        pos = 0;
      } else {
        pos = nextCombination(comb, nrings);
      }
      if (pos == -1) continue;
      std::vector<int> curRs;
      for (int k : comb) curRs.push_back(fused[k]);
      if (!neighMap.empty() && !checkFused(curRs)) continue;
      std::vector<int> inSystem(natoms, 0);
      for (int r : curRs) for (int i : cRings[r]) ++inSystem[i];
      std::vector<int> unon;
      for (int i = 0; i < natoms; ++i) if (inSystem[i] == 1 || inSystem[i] == 2) unon.push_back(i);
      if (applyHuckel(unon)) markAromatic(curRs, doneBonds);
    }
  };
  std::vector<char> fusDone(nc, 0);
  int curr = 0;
  while (curr < nc) {
    std::vector<int> fused;
    pickFused(curr, fused, fusDone);
    applyHuckelToFused(fused);
    int rix = 0;
    for (; rix < nc; ++rix) if (!fusDone[rix]) { curr = rix; break; }
    if (rix == nc) break;
  }
}

// rdkitMolecule (rdkit-view.js): RDKit's bond order, ring information and perceived aromaticity
inline RMolecule rdkitMolecule(const Graph& g) {
  RMolecule m;
  int n = (int)g.atoms.size();
  std::vector<int> rdOrder = rdkitBondOrder(g.bonds);
  m.rdOf.assign(g.bonds.size(), 0);
  for (size_t rd = 0; rd < rdOrder.size(); ++rd) m.rdOf[rdOrder[rd]] = (int)rd;
  for (int ours : rdOrder) {
    const Bond& b = g.bonds[ours];
    RBond r;
    r.ours = ours;
    bool closer = b.ring && !b.fromOpener;
    r.a = closer ? b.to : b.from;
    r.b = closer ? b.from : b.to;
    r.order = b.order;
    r.type = b.order == 1 ? SINGLE : b.order == 2 ? DOUBLE : b.order == 3 ? TRIPLE : 0;
    m.bonds.push_back(r);
  }
  m.atomBonds.assign(n, {});
  for (size_t k = 0; k < m.bonds.size(); ++k) { m.atomBonds[m.bonds[k].a].push_back((int)k); m.atomBonds[m.bonds[k].b].push_back((int)k); }
  for (auto& a : g.atoms) {
    RAtom r;
    r.element = a.element; r.isotope = a.isotope; r.charge = a.charge; r.map = a.mapClass;
    r.hs = a.hasHydrogens ? a.hydrogens : 0;
    r.explicitHs = a.bracket ? r.hs : 0;
    m.atoms.push_back(r);
  }
  m.rings = smallestRings(g);
  auto key = [](int x, int y) { return x < y ? std::make_pair(x, y) : std::make_pair(y, x); };
  std::map<std::pair<int, int>, int> byPair;
  for (size_t k = 0; k < m.bonds.size(); ++k) byPair[key(m.bonds[k].a, m.bonds[k].b)] = (int)k;
  for (auto& ring : m.rings) {
    std::vector<int> br;
    for (size_t k = 0; k < ring.size(); ++k) br.push_back(byPair.at(key(ring[k], ring[(k + 1) % ring.size()])));
    m.bondRings.push_back(br);
  }
  m.bondRingCount.assign(m.bonds.size(), 0);
  m.bondMinRing.assign(m.bonds.size(), 0);
  for (size_t r = 0; r < m.rings.size(); ++r) {
    for (int atom : m.rings[r]) ++m.atoms[atom].rings;
    for (int b : m.bondRings[r]) {
      ++m.bondRingCount[b];
      if (m.bondMinRing[b] == 0 || (int)m.rings[r].size() < m.bondMinRing[b]) m.bondMinRing[b] = (int)m.rings[r].size();
    }
  }
  perceiveAromaticity(m);
  return m;
}

// ---------------------------------------------------------------- Chirality.cpp (legacy)
inline int twiceBondType(int type) {
  return type == SINGLE ? 2 : type == DOUBLE ? 4 : type == TRIPLE ? 6 : type == AROMATIC ? 3 : 0;
}

inline void iterateCIPRanks(const RMolecule& m, const std::vector<long long>& invars, std::vector<int>& ranks, bool seedWithInvars) {
  int numAtoms = (int)m.atoms.size();
  std::vector<std::vector<long long>> entries(numAtoms);
  for (int i = 0; i < numAtoms; ++i) entries[i] = {invars[i]};
  struct Sortable { int atom; int rank; };
  std::vector<Sortable> sortable(numAtoms);
  for (int i = 0; i < numAtoms; ++i) sortable[i] = {i, -1};
  auto less = [&](const Sortable& p, const Sortable& q) { return entries[p.atom] < entries[q.atom]; };
  std::vector<std::pair<int, int>> segments;
  auto findSegments = [&]() {
    segments.clear();
    int numIndependent = (int)sortable.size();
    int current = 0, running = 0;
    sortable[0].rank = running;
    bool inEqual = false;
    for (int i = 1; i < (int)sortable.size(); ++i) {
      if (entries[sortable[current].atom] == entries[sortable[i].atom]) {
        sortable[i].rank = running;
        --numIndependent;
        if (!inEqual) { inEqual = true; segments.push_back({i - 1, -1}); }
      } else {
        ++running;
        sortable[i].rank = running;
        current = i;
        if (inEqual) { segments.back().second = i; inEqual = false; }
      }
    }
    if (inEqual) segments.back().second = (int)sortable.size() - 1;
    return numIndependent;
  };
  auto recompute = [&]() { for (auto& e : sortable) ranks[e.atom] = e.rank; };
  std::stable_sort(sortable.begin(), sortable.end(), less);
  int numRanks = findSegments();
  recompute();
  for (int i = 0; i < numAtoms; ++i) {
    if (seedWithInvars) entries[i][0] = invars[i];
    else { entries[i][0] = m.atoms[i].element; entries[i].push_back(ranks[i]); }
  }
  size_t cipRankIndex = seedWithInvars ? 1 : 2;
  int maxIts = numAtoms / 2 + 1, numIts = 0, lastNumRanks = -1;
  struct Feature { int count; int idx; };
  std::vector<std::vector<Feature>> features(numAtoms);
  for (int i = 0; i < numAtoms; ++i) {
    for (int b : m.atomBonds[i]) {
      int nbr = m.other(b, i);
      int count;
      int nd = (int)m.atomBonds[nbr].size();
      if (m.bonds[b].type == DOUBLE && m.atoms[nbr].element == 15 && (nd == 3 || nd == 4)) count = 1;
      else count = twiceBondType(m.bonds[b].type);
      features[i].push_back({count, nbr});
    }
    features[i].push_back({0, 0});
  }
  while (!segments.empty() && numIts < maxIts && (lastNumRanks < 0 || lastNumRanks < numRanks)) {
    for (int index = 0; index < numAtoms; ++index) {
      auto& list = features[index];
      if (list.size() - 1 > 1) stableInsertion(list, [&](const Feature& p, const Feature& q) { return ranks[q.idx] - ranks[p.idx] < 0; });
      auto& entry = entries[index];
      for (auto& f : list) for (int c = 0; c < f.count; ++c) entry.push_back(ranks[f.idx] + 1);
      for (int h = 0; h < m.atoms[index].hs; ++h) entry.push_back(0);
    }
    lastNumRanks = numRanks;
    for (auto& [first, last] : segments) std::stable_sort(sortable.begin() + first, sortable.begin() + last + 1, less);
    numRanks = findSegments();
    recompute();
    if (lastNumRanks != numRanks) {
      for (int i = 0; i < numAtoms; ++i) {
        entries[i].resize(cipRankIndex + 1, 0);
        entries[i][cipRankIndex] = ranks[i];
      }
    }
    ++numIts;
  }
}

inline std::vector<int> assignAtomCIPRanks(const RMolecule& m) {
  std::vector<long long> invars;
  for (auto& atom : m.atoms) {
    long long num = atom.element % 128;
    int mass = 0;
    if (atom.isotope) {
      mass = atom.isotope - commonIsotope(atom.element);
      if (mass >= 0) mass += 1;
    }
    mass += 512;
    mass = mass < 0 ? 0 : mass % 1024;
    int mapnum = atom.map ? atom.map : -1;
    mapnum = (mapnum + 1) % 1024;
    invars.push_back(((num * 1024) + mass) * 1024 + mapnum);
  }
  std::vector<int> ranks(m.atoms.size(), 0);
  iterateCIPRanks(m, invars, ranks, false);
  return ranks;
}

inline void legacyStereoPerception(const Graph& g, RMolecule& m) {
  auto& atoms = m.atoms;
  auto& bonds = m.bonds;
  auto& atomBonds = m.atomBonds;
  int na = (int)atoms.size();
  auto degree = [&](int i) { return (int)atomBonds[i].size(); };
  auto explicitValence = [&](int i) {
    double t = atoms[i].explicitHs;
    for (int b : atomBonds[i]) t += bonds[b].type == AROMATIC ? 1.5 : bonds[b].order;
    return t;
  };
  std::vector<char> cip(na, 0);              // 0 none, 'R', 'S'
  auto shouldDetect = [&](int b) { return m.bondRingCount[b] == 0 || m.bondMinRing[b] >= 8; };
  auto direction = [&](int b, int atom) -> char {
    if (bonds[b].ours < 0) return 0;
    const Bond& ours = g.bonds[bonds[b].ours];
    if (ours.direction == 0) return 0;
    if (ours.from == atom) return ours.direction;
    return ours.direction == '/' ? '\\' : '/';
  };
  auto isBridgehead = [&](int i) {
    if (degree(i) < 3) return false;
    std::vector<int> ringBonds;
    for (int b : atomBonds[i]) if (m.bondRingCount[b] > 0) ringBonds.push_back(b);
    if (ringBonds.size() < 3) return false;
    auto has = [](const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); };
    const auto& br = m.bondRings;
    std::vector<char> overlap(br.size(), 0);
    for (size_t r = 0; r < br.size(); ++r) {
      bool atomInR = false;
      for (int b : br[r]) if (has(ringBonds, b)) atomInR = true;
      if (!atomInR) continue;
      for (size_t s = r + 1; s < br.size(); ++s) {
        int shared = 0;
        bool inS = false;
        for (int b : br[s]) {
          if (has(ringBonds, b)) inS = true;
          if (has(br[r], b)) ++shared;
          if (shared >= 2 && inS) { overlap[r] = 1; overlap[s] = 1; break; }
        }
      }
      if (!overlap[r]) return false;
    }
    return true;
  };
  auto nConjugated = [&](int i) {
    for (int b : atomBonds[i]) {
      if (bonds[b].type != SINGLE) return true;
      for (int c : atomBonds[m.other(b, i)]) if (bonds[c].type != SINGLE) return true;
    }
    return false;
  };
  struct Potential { bool legal, dupes; };
  auto potentialCentre = [&](int i, const std::vector<int>* ranks) {
    bool legal = true, dupes = false;
    int nz = degree(i), tnz = nz + atoms[i].hs, z = atoms[i].element;
    if (tnz > 4) legal = false;
    else {
      if (tnz < 3) legal = false;
      else if (nz < 3 && z != 15 && z != 33) legal = false;
      else if (nz == 3) {
        if (atoms[i].hs == 1) {
          for (int b : atomBonds[i]) {
            int o = m.other(b, i);
            if (atoms[o].element == 1 && atoms[o].isotope == 0) legal = false;
          }
        } else {
          legal = false;
          if (z == 7) {
            if (!nConjugated(i) && (m.inRingOfSize(i, 3) || isBridgehead(i))) legal = true;
          } else if (z == 15 || z == 33) {
            legal = true;
          } else if (z == 16 || z == 34) {
            double ev = explicitValence(i);
            if (ev == 4 || (ev == 3 && atoms[i].charge == 1)) legal = true;
          }
        }
      }
      if (legal && ranks) {
        std::set<int> seen;
        for (int b : atomBonds[i]) {
          int r = (*ranks)[m.other(b, i)];
          if (seen.count(r)) { dupes = true; break; }
          seen.insert(r);
        }
      }
    }
    return Potential{legal, dupes};
  };

  for (auto& b : bonds) b.stereo = STEREONONE;
  bool hasStereoAtoms = false, hasPotentialStereoAtoms = false;
  for (int i = 0; i < na; ++i) {
    if (!hasStereoAtoms && atoms[i].tag != CHI_UNSPECIFIED) hasStereoAtoms = true;
    else if (!hasPotentialStereoAtoms) hasPotentialStereoAtoms = potentialCentre(i, nullptr).legal;
  }
  bool hasStereoBonds = false, hasPotentialStereoBonds = false;
  for (int b = 0; b < (int)bonds.size(); ++b) {
    if (bonds[b].type != DOUBLE || hasStereoBonds) continue;
    bool specified = false;
    for (int end : {bonds[b].a, bonds[b].b}) {
      bool any = false;
      for (int c : atomBonds[end]) if (direction(c, end) != 0) any = true;
      if (any) { hasStereoBonds = true; specified = true; break; }
    }
    if (!hasPotentialStereoBonds && !specified && shouldDetect(b)) hasPotentialStereoBonds = true;
  }
  std::vector<int> ranks;
  bool haveRanks = false;
  auto getRanks = [&]() { if (!haveRanks) { ranks = assignAtomCIPRanks(m); haveRanks = true; } };

  auto assignAtomCodes = [&](bool& changed) {
    changed = false;
    int unassigned = 0;
    for (int i = 0; i < na; ++i) {
      int tag = atoms[i].tag;
      if (tag == CHI_UNSPECIFIED || cip[i]) continue;
      getRanks();
      Potential p = potentialCentre(i, &ranks);
      if (p.legal) ++unassigned;
      if (p.legal && !p.dupes) {
        changed = true;
        --unassigned;
        struct Nbr { int rank, bond; };
        std::vector<Nbr> nbrs;
        for (int b : atomBonds[i]) nbrs.push_back({ranks[m.other(b, i)], b});
        stableInsertion(nbrs, [](const Nbr& p, const Nbr& q) { return p.rank - q.rank < 0; });
        std::vector<int> probe;
        for (auto& x : nbrs) probe.push_back(x.bond);
        int swaps = countSwaps(probe, atomBonds[i]);
        if (nbrs.size() == 3 && atoms[i].hs == 1) ++swaps;
        int t = tag;
        if (swaps % 2) t = t == CHI_CCW ? CHI_CW : CHI_CCW;
        cip[i] = t == CHI_CCW ? 'S' : 'R';
      }
    }
    return unassigned > 0;
  };
  struct Dir { int atom; char dir; };
  auto neighbourDirs = [&](int atom, int ref) {
    bool seenDir = false;
    std::vector<Dir> list;
    for (int b : atomBonds[atom]) {
      if (b == ref) continue;
      char dir = direction(b, atom);
      if (dir != 0) seenDir = true;
      list.push_back({m.other(b, atom), dir});
    }
    if (!seenDir) return std::vector<Dir>{};
    if (list.size() == 2 && ranks[list[0].atom] == ranks[list[1].atom]) return std::vector<Dir>{};
    if (list[0].dir == 0) list[0].dir = list[1].dir == '\\' ? '/' : '\\';
    else if (list.size() > 1 && list[1].dir == 0) list[1].dir = list[0].dir == '\\' ? '/' : '\\';
    return list;
  };
  auto assignBondCodes = [&](bool& assigned) {
    assigned = false;
    int unassigned = 0;
    for (int b = 0; b < (int)bonds.size(); ++b) {
      RBond& bond = bonds[b];
      if (bond.type != DOUBLE || bond.stereo != STEREONONE) continue;
      getRanks();
      if (!shouldDetect(b)) continue;
      int da = degree(bond.a), db = degree(bond.b);
      if (!((da == 2 || da == 3) && (db == 2 || db == 3))) continue;
      ++unassigned;
      auto begin = neighbourDirs(bond.a, b);
      auto end = neighbourDirs(bond.b, b);
      if (begin.empty() || end.empty()) continue;
      auto pick = [&](const std::vector<Dir>& list) {
        return list.size() == 1 || ranks[list[0].atom] > ranks[list[1].atom] ? list[0] : list[1];
      };
      auto conflicting = [](const std::vector<Dir>& list) { return list.size() == 2 && list[0].dir == list[1].dir; };
      if (conflicting(begin) || conflicting(end)) {
        bond.stereo = STEREONONE;
        assigned = true;
      } else {
        bond.stereo = pick(begin).dir == pick(end).dir ? STEREOZ : STEREOE;
        assigned = true;
      }
      --unassigned;
    }
    return unassigned > 0;
  };

  bool keepGoing = hasStereoAtoms || hasStereoBonds;
  while (keepGoing) {
    bool changedAtoms = false, changedBonds = false;
    if (hasStereoAtoms || hasPotentialStereoAtoms) hasStereoAtoms = assignAtomCodes(changedAtoms);
    if (hasStereoBonds || hasPotentialStereoBonds) hasStereoBonds = assignBondCodes(changedBonds);
    keepGoing = (hasStereoAtoms || hasStereoBonds) && (changedAtoms || changedBonds);
    if (keepGoing) {
      long long factor = 100;
      while (factor < na) factor *= 10;
      std::vector<long long> invars;
      for (int i = 0; i < na; ++i) {
        long long value = ranks[i] * factor;
        if (cip[i] == 'S') value += 10;
        else if (cip[i] == 'R') value += 20;
        for (int c : atomBonds[i]) {
          if (bonds[c].type == DOUBLE) {
            if (bonds[c].stereo == STEREOE) value += 1;
            else if (bonds[c].stereo == STEREOZ) value += 2;
          }
        }
        invars.push_back(value);
      }
      iterateCIPRanks(m, invars, ranks, true);
    }
  }

  std::map<int, bool> ringCandidate;
  auto candidateForRing = [&](int i) {
    auto it = ringCandidate.find(i);
    if (it != ringCandidate.end()) return it->second;
    bool res = false;
    if (atoms[i].rings > 0) {
      if (atoms[i].element == 7 && degree(i) + atoms[i].hs == 3 && !m.inRingOfSize(i, 3) && !isBridgehead(i)) return false;
      std::vector<int> nonRing, ringNbrs;
      std::set<int> ringRanks;
      for (int b : atomBonds[i]) {
        int o = m.other(b, i);
        if (m.bondRingCount[b] == 0) nonRing.push_back(o);
        else { ringNbrs.push_back(o); ringRanks.insert(ranks[o]); }
      }
      if (nonRing.size() == 2) res = ranks[nonRing[0]] != ranks[nonRing[1]] && ringNbrs.size() != ringRanks.size();
      else if (nonRing.size() == 1) res = ringNbrs.size() > ringRanks.size();
      else if (nonRing.empty())
        res = (ringNbrs.size() == 4 && ringRanks.size() == 3) || (ringNbrs.size() == 3 && ringRanks.size() == 2);
    }
    ringCandidate[i] = res;
    return res;
  };
  std::vector<char> possible(na, 0), hasRingProp(na, 0), atomsSeen(na, 0), atomsUsed(na, 0), bondsSeen(bonds.size(), 0);
  for (int i = 0; i < na; ++i) {
    if (atomsSeen[i]) continue;
    if (atoms[i].tag == CHI_UNSPECIFIED || cip[i] || atoms[i].rings == 0 || !candidateForRing(i)) continue;
    std::deque<int> queue;
    for (int b : atomBonds[i]) {
      if (bondsSeen[b]) continue;
      bondsSeen[b] = 1;
      if (m.bondRingCount[b] > 0) {
        int o = m.other(b, i);
        if (!atomsSeen[o]) { queue.push_back(o); atomsUsed[o] = 1; }
      }
    }
    int partners = 0;
    while (!queue.empty()) {
      int r = queue.front();
      queue.pop_front();
      atomsSeen[r] = 1;
      if (atoms[r].tag != CHI_UNSPECIFIED && !cip[r] && candidateForRing(r)) {
        ++partners;
        hasRingProp[r] = 1; possible[r] = 1; possible[i] = 1;
      }
      for (int b : atomBonds[r]) {
        if (bondsSeen[b]) continue;
        bondsSeen[b] = 1;
        if (m.bondRingCount[b] > 0) {
          int o = m.other(b, r);
          if (!atomsSeen[o] && !atomsUsed[o]) { queue.push_back(o); atomsUsed[o] = 1; }
        }
      }
    }
    if (partners > 0) hasRingProp[i] = 1;
    else possible[i] = 0;
    atomsSeen[i] = 1;
  }
  for (int i = 0; i < na; ++i)
    if (atoms[i].tag != CHI_UNSPECIFIED && !cip[i] && (!possible[i] || !hasRingProp[i])) atoms[i].tag = CHI_UNSPECIFIED;
}

// rdkitView: Chem.AddHs(Chem.MolFromSmiles(smiles)), as rdkit-view.js builds it
struct View { RMolecule m; int heavyCount = 0; };
inline View rdkitView(const std::string& smiles) {
  Graph g = parseSmiles(smiles, true);
  int n = (int)g.atoms.size();
  auto lists = adjacency(g);
  View v;
  v.m = rdkitMolecule(g);
  RMolecule& m = v.m;
  for (int index = 0; index < n; ++index) {
    const Atom& atom = g.atoms[index];
    if (atom.chirality != 1 && atom.chirality != 2) continue;
    std::vector<int> written;
    if (!writtenNeighbourOrder(g, lists, index, written)) continue;
    int hydrogens = 0;
    for (int e : written) if (e == -1) ++hydrogens;
    if (hydrogens != m.atoms[index].hs || hydrogens > 1) continue;
    std::vector<int> ref;
    for (int b : m.atomBonds[index]) ref.push_back(m.other(b, index));
    if (hydrogens == 1) ref.push_back(-1);
    if (ref.size() != written.size() || ref.size() < 3) continue;
    int swaps = countSwaps(ref, written);
    // RDKit's chiralAtomNeedsTagInversion: degree three, no bracket H, one ring-closure digit, no multiple bond
    int degree = 0, merged = 0, closures = 0;
    bool unsaturated = false;
    for (int e : g.writtenNeighbours[index]) {
      if (e == -2) { ++degree; ++merged; continue; }
      if (e < 0) continue;
      ++degree;
      if (g.bonds[e].ring) ++closures;
      if (g.bonds[e].order > 1 || g.bonds[e].aromatic) unsaturated = true;
    }
    int bracketHs = (atom.hasHydrogens ? atom.hydrogens : 0) - merged;
    if (degree == 3 && bracketHs != 1 && closures == 1 && !unsaturated) ++swaps;
    int tag = atom.chirality == 1 ? CHI_CCW : CHI_CW;
    if (swaps % 2) tag = tag == CHI_CCW ? CHI_CW : CHI_CCW;
    m.atoms[index].tag = tag;
  }
  legacyStereoPerception(g, m);
  // AddHs
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < m.atoms[i].hs; ++k) {
      int h = (int)m.atoms.size();
      RAtom ha;
      ha.element = 1;
      m.atoms.push_back(ha);
      m.atomBonds.emplace_back();
      RBond hb;
      hb.a = i; hb.b = h; hb.order = 1; hb.type = SINGLE;
      m.bonds.push_back(hb);
      m.atomBonds[i].push_back((int)m.bonds.size() - 1);
      m.atomBonds[h].push_back((int)m.bonds.size() - 1);
    }
  }
  for (auto& a : m.atoms) a.hs = 0;
  v.heavyCount = n;
  return v;
}

// ---------------------------------------------------------------- new_canon.h / new_canon.cpp
struct BondHolder { int bondType, bondStereo, nbrSymClass, nbrIdx, stype, bondIdx; };
struct CanonAtom {
  const RAtom* atom;
  int index, degree, totalNumHs;
  std::vector<int> nbrIds, neighborNum, revistedNeighbors;
  std::vector<BondHolder> bonds;
};

inline int compareStereo(const BondHolder& x, const BondHolder& y) {
  int st1 = x.stype, st2 = y.stype;
  if (st1 == STEREONONE) return st2 == STEREONONE ? 0 : -1;
  if (st2 == STEREONONE) return 1;
  if (st1 == STEREOANY) return st2 == STEREOANY ? 0 : -1;
  if (st2 == STEREOANY) return 1;
  if ((st1 == STEREOE || st1 == STEREOZ) && (st2 == STEREOE || st2 == STEREOZ)) return st1 < st2 ? -1 : st1 > st2 ? 1 : 0;
  throw std::runtime_error("canonicalRankAtoms: cis/trans bond stereo is not implemented");
}
inline int compareBonds(const BondHolder& x, const BondHolder& y) {
  if (x.bondType != y.bondType) return x.bondType < y.bondType ? -1 : 1;
  if (x.bondStereo != y.bondStereo) return x.bondStereo < y.bondStereo ? -1 : 1;
  int scdiv = x.nbrSymClass - y.nbrSymClass;
  if (scdiv) return scdiv;
  if (x.bondStereo && y.bondStereo) {
    int cs = compareStereo(x, y);
    if (cs) return cs;
  }
  return 0;
}
inline bool greater(const BondHolder& x, const BondHolder& y) { return compareBonds(x, y) > 0; }

inline void updateAtomNeighborIndex(std::vector<CanonAtom>& atoms, std::vector<BondHolder>& nbrs) {
  for (auto& nbr : nbrs) nbr.nbrSymClass = atoms[nbr.nbrIdx].index;
  for (size_t i = 1; i < nbrs.size(); ++i) {
    if (!greater(nbrs[i], nbrs[i - 1])) continue;
    BondHolder value = nbrs[i];
    size_t j = i;
    do {
      nbrs[j] = nbrs[j - 1];
      --j;
    } while (j && greater(value, nbrs[j - 1]));
    nbrs[j] = value;
  }
}

inline void compareRingAtomsConcerningNumNeighbors(std::vector<CanonAtom>& atoms, int nAtoms, const std::function<bool(int)>& inRing) {
  for (int idx = 0; idx < nAtoms; ++idx) {
    if (!inRing(idx)) continue;
    std::vector<char> visited(nAtoms, 0), lastLevel(nAtoms, 0), currentLevel(nAtoms, 0);
    std::vector<int> revisited(nAtoms, 0);
    std::vector<int> neighborNum, revistedNeighbors;
    std::vector<int> neighbors = {idx};
    std::vector<int> lastIndices;
    while (!neighbors.empty()) {
      int numLevelNbrs = 0;
      std::vector<int> nextLevel;
      for (int nidx : neighbors) {
        if (!inRing(nidx)) continue;
        lastLevel[nidx] = 1;
        lastIndices.push_back(nidx);
        visited[nidx] = 1;
        for (int iidx : atoms[nidx].nbrIds) {
          if (!visited[iidx]) {
            currentLevel[iidx] = 1;
            ++numLevelNbrs;
            visited[iidx] = 1;
            nextLevel.push_back(iidx);
          }
        }
      }
      std::vector<int> modified;
      for (int i : nextLevel) {
        for (int jidx : atoms[i].nbrIds) {
          if (currentLevel[jidx] || lastLevel[jidx]) {
            if (revisited[jidx] == 0) modified.push_back(jidx);
            revisited[jidx] += 1;
          }
        }
      }
      for (int i : lastIndices) lastLevel[i] = 0;
      lastIndices = nextLevel;
      for (int i : nextLevel) lastLevel[i] = 1;
      for (int i : nextLevel) currentLevel[i] = 0;
      std::vector<int> tmp;
      for (int i : modified) tmp.push_back(revisited[i]);
      std::sort(tmp.begin(), tmp.end());
      tmp.push_back(-1);
      revistedNeighbors.insert(revistedNeighbors.end(), tmp.begin(), tmp.end());
      for (int i : modified) revisited[i] = 0;
      neighborNum.push_back(numLevelNbrs);
      neighborNum.push_back(-1);
      neighbors = nextLevel;
    }
    atoms[idx].neighborNum = neighborNum;
    atoms[idx].revistedNeighbors = revistedNeighbors;
  }
}

// Canon::rankMolAtoms over a View, at the Python defaults
inline std::vector<int> rankMolAtoms(const View& view) {
  const RMolecule& m = view.m;
  int nAts = (int)m.atoms.size();
  if (nAts == 0) return {};
  auto inRing = [&](int i) { return m.atoms[i].rings > 0; };
  std::vector<CanonAtom> atoms(nAts);
  for (int i = 0; i < nAts; ++i) {
    CanonAtom& ca = atoms[i];
    ca.atom = &m.atoms[i];
    ca.index = i;
    ca.degree = (int)m.atomBonds[i].size();
    ca.totalNumHs = m.atoms[i].hs;
    for (int b : m.atomBonds[i]) ca.nbrIds.push_back(m.other(b, i));
  }
  for (int i = 0; i < nAts; ++i) {
    for (int b : m.atomBonds[i]) {
      const RBond& bond = m.bonds[b];
      atoms[i].bonds.push_back({bond.aromatic ? (int)AROMATIC : bond.type, bond.stereo, 0, m.other(b, i), bond.stereo, b});
    }
    stableInsertion(atoms[i].bonds, [](const BondHolder& v, const BondHolder& e) { return greater(v, e); });
  }

  auto getChiralRank = [&](int i) {
    std::vector<int> perm;
    for (int nbr : atoms[i].nbrIds) {
      int rnk = atoms[nbr].index;
      if (std::find(perm.begin(), perm.end(), rnk) != perm.end()) break;
      perm.push_back(rnk);
    }
    int res = 0;
    if ((int)perm.size() == atoms[i].degree) {
      int ctag = atoms[i].atom->tag;
      if (ctag == CHI_CW || ctag == CHI_CCW) {
        std::vector<int> sorted = perm;
        std::sort(sorted.begin(), sorted.end());
        int nswaps = countSwaps(perm, sorted);
        res = ctag == CHI_CW ? 2 : 1;
        if (nswaps % 2) res = res == 2 ? 1 : 2;
      }
    }
    return res;
  };
  auto cmpInts = [](long long a, long long b) { return a < b ? -1 : 1; };
  bool useNbrs = false;
  auto compareNbrLists = [&](int i, int j, bool sizes) {
    updateAtomNeighborIndex(atoms, atoms[i].bonds);
    updateAtomNeighborIndex(atoms, atoms[j].bonds);
    const auto& bi = atoms[i].bonds;
    const auto& bj = atoms[j].bonds;
    for (size_t k = 0; k < bi.size() && k < bj.size(); ++k) {
      int c = compareBonds(bi[k], bj[k]);
      if (c) return c;
    }
    if (sizes && bi.size() != bj.size()) return bi.size() < bj.size() ? -1 : 1;
    return 0;
  };
  std::function<int(int, int)> ftor = [&](int i, int j) -> int {
    if (atoms[i].index != atoms[j].index) return cmpInts(atoms[i].index, atoms[j].index);
    if (atoms[i].atom->map != atoms[j].atom->map) return cmpInts(atoms[i].atom->map, atoms[j].atom->map);
    if (atoms[i].degree != atoms[j].degree) return cmpInts(atoms[i].degree, atoms[j].degree);
    if (atoms[i].atom->element != atoms[j].atom->element) return cmpInts(atoms[i].atom->element, atoms[j].atom->element);
    if (atoms[i].atom->isotope != atoms[j].atom->isotope) return cmpInts(atoms[i].atom->isotope, atoms[j].atom->isotope);
    if (atoms[i].totalNumHs != atoms[j].totalNumHs) return cmpInts(atoms[i].totalNumHs, atoms[j].totalNumHs);
    // RDKit compares the charge as an unsigned int: a negative one is above every positive one
    unsigned int ci = (unsigned int)atoms[i].atom->charge, cj = (unsigned int)atoms[j].atom->charge;
    if (ci != cj) return ci < cj ? -1 : 1;
    int ti = atoms[i].atom->tag != CHI_UNSPECIFIED ? 1 : 0, tj = atoms[j].atom->tag != CHI_UNSPECIFIED ? 1 : 0;
    if (ti != tj) return cmpInts(ti, tj);
    if (ti && tj) {
      int ri = getChiralRank(i), rj = getChiralRank(j);
      if (ri != rj) return cmpInts(ri, rj);
    }
    if (useNbrs) return compareNbrLists(i, j, true);
    return 0;
  };
  auto numSwaps = [&](const std::vector<BondHolder>& nbrs, int atomIdx) {
    std::vector<std::pair<int, int>> result;
    bool isRingAtom = inRing(atomIdx);
    for (const auto& nbr : nbrs) {
      int nbrIdx = nbr.nbrIdx;
      std::vector<int> seen;
      bool tooMany = false;
      if (isRingAtom && atoms[nbrIdx].atom->tag != CHI_UNSPECIFIED) {
        std::vector<int> ref;
        for (int k = 0; k < atoms[nbrIdx].degree; ++k) {
          int nn = atoms[nbrIdx].nbrIds[k];
          ref.push_back(nn);
          if (atomIdx != nn) {
            if (std::find(seen.begin(), seen.end(), atoms[nn].index) != seen.end()) tooMany = true;
            else seen.push_back(atoms[nn].index);
          }
        }
        std::vector<int> probe = {atomIdx};
        for (const auto& bond : atoms[nbrIdx].bonds) if (bond.nbrIdx != atomIdx) probe.push_back(bond.nbrIdx);
        if (tooMany) result.push_back({nbr.nbrSymClass, 0});
        else {
          int nSwaps = countSwaps(ref, probe);
          int tag = atoms[nbrIdx].atom->tag;
          if (tag == CHI_CW) result.push_back({nbr.nbrSymClass, nSwaps % 2 ? 2 : 1});
          else if (tag == CHI_CCW) result.push_back({nbr.nbrSymClass, nSwaps % 2 ? 1 : 2});
        }
      } else {
        result.push_back({nbr.nbrSymClass, 0});
      }
    }
    std::sort(result.begin(), result.end());
    return result;
  };
  std::function<int(int, int)> chiralityFtor = [&](int i, int j) -> int {
    int c = compareNbrLists(i, j, false);
    if (c) return c;
    auto si = numSwaps(atoms[i].bonds, i);
    auto sj = numSwaps(atoms[j].bonds, j);
    for (size_t k = 0; k < si.size() && k < sj.size(); ++k) {
      int d = si[k].second - sj[k].second;
      if (d) return d;
    }
    return 0;
  };
  std::function<int(int, int)> symmetryFtor = [&](int i, int j) -> int {
    if (atoms[i].neighborNum < atoms[j].neighborNum) return -1;
    if (atoms[j].neighborNum < atoms[i].neighborNum) return 1;
    if (atoms[i].revistedNeighbors < atoms[j].revistedNeighbors) return -1;
    if (atoms[j].revistedNeighbors < atoms[i].revistedNeighbors) return 1;
    return compareNbrLists(i, j, true);
  };

  // order at [0, n), the hanoi scratch at [n, 2n): a C pointer is an offset, memmove is std::memmove
  std::vector<int> mem(2 * nAts, 0);
  const int T = nAts;
  std::vector<int> count(nAts, 0), next(nAts, 0), changed(nAts, 1);
  std::vector<char> touched(nAts, 0);
  int activeset = -1;
  auto move = [&](int dst, int src, int len) { if (len > 0) std::memmove(&mem[dst], &mem[src], (size_t)len * sizeof(int)); };
  std::function<bool(int, int, int, const std::function<int(int, int)>&)> hanoi =
      [&](int base, int nel, int temp, const std::function<int(int, int)>& compar) -> bool {
    if (nel == 1) { count[mem[base]] = 1; return false; }
    if (nel == 2) {
      int n1 = mem[base], n2 = mem[base + 1];
      int stat = (changed[n1] || changed[n2]) ? compar(n1, n2) : 0;
      if (stat == 0) { count[n1] = 2; count[n2] = 0; return false; }
      count[n1] = 1; count[n2] = 1;
      if (stat > 0) { mem[base] = n2; mem[base + 1] = n1; }
      return false;
    }
    int n1 = nel / 2, n2 = nel - n1;
    int b1 = base, t1 = temp, b2 = base + n1, t2 = temp + n1;
    int s1, s2, ptr;
    bool result;
    if (hanoi(b1, n1, t1, compar)) {
      s2 = hanoi(b2, n2, t2, compar) ? t2 : b2;
      result = false; ptr = base; s1 = t1;
    } else {
      s2 = hanoi(b2, n2, t2, compar) ? t2 : b2;
      result = true; ptr = temp; s1 = b1;
    }
    for (;;) {
      int stat = (changed[mem[s1]] || changed[mem[s2]]) ? compar(mem[s1], mem[s2]) : 0;
      int len1 = count[mem[s1]], len2 = count[mem[s2]];
      if (stat == 0) {
        count[mem[s1]] = len1 + len2;
        count[mem[s2]] = 0;
        move(ptr, s1, len1);
        ptr += len1; n1 -= len1;
        if (n1 == 0) { if (ptr != s2) move(ptr, s2, n2); return result; }
        s1 += len1;
        move(ptr, s2, len2);
        ptr += len2; n2 -= len2;
        if (n2 == 0) { move(ptr, s1, n1); return result; }
        s2 += len2;
      } else if (stat < 0 && len1 > 0) {
        move(ptr, s1, len1);
        ptr += len1; n1 -= len1;
        if (n1 == 0) { if (ptr != s2) move(ptr, s2, n2); return result; }
        s1 += len1;
      } else if (stat > 0 && len2 > 0) {
        move(ptr, s2, len2);
        ptr += len2; n2 -= len2;
        if (n2 == 0) { move(ptr, s1, n1); return result; }
        s2 += len2;
      } else {
        throw std::runtime_error("canonicalRankAtoms: hanoi reached an impossible state");
      }
    }
  };
  auto refinePartitions = [&](const std::function<int(int, int)>& compar) {
    int symclass = 0;
    while (activeset != -1) {
      int partition = activeset;
      activeset = next[partition];
      next[partition] = -2;
      int len = count[partition];
      int offset = atoms[partition].index;
      if (hanoi(offset, len, T, compar)) move(offset, T, len);
      for (int k = 0; k < len; ++k) changed[mem[offset + k]] = 0;
      int index = mem[offset];
      for (int i = count[index]; i < len; ++i) {
        index = mem[offset + i];
        if (count[index]) symclass = offset + i;
        atoms[index].index = symclass;
        for (int nbor : atoms[index].nbrIds) changed[nbor] = 1;
      }
      index = mem[offset];
      for (int i = count[index]; i < len; ++i) {
        index = mem[offset + i];
        for (int nbor : atoms[index].nbrIds) touched[atoms[nbor].index] = 1;
      }
      for (int ii = 0; ii < nAts; ++ii) {
        if (touched[ii]) {
          partition = mem[ii];
          if (count[partition] > 1 && next[partition] == -2) { next[partition] = activeset; activeset = partition; }
          touched[ii] = 0;
        }
      }
    }
  };
  auto activatePartitions = [&]() {
    activeset = -1;
    std::fill(next.begin(), next.end(), -2);
    int i = 0;
    do {
      int j = mem[i];
      if (count[j] > 1) { next[j] = activeset; activeset = j; i += count[j]; }
      else ++i;
    } while (i < nAts);
    for (int k = 0; k < nAts; ++k) changed[mem[k]] = 1;
  };
  auto breakTies = [&](const std::function<int(int, int)>& compar) {
    for (int i = 0; i < nAts; ++i) {
      int partition = mem[i];
      int oldPart = atoms[partition].index;
      while (count[partition] > 1) {
        int len = count[partition];
        int offset = atoms[partition].index + len - 1;
        int index = mem[offset];
        atoms[index].index = offset;
        count[partition] = len - 1;
        count[index] = 1;
        if (atoms[index].degree < 1) continue;
        for (int nbor : atoms[index].nbrIds) { touched[atoms[nbor].index] = 1; changed[nbor] = 1; }
        for (int ii = 0; ii < nAts; ++ii) {
          if (touched[ii]) {
            int npart = mem[ii];
            if (count[npart] > 1 && next[npart] == -2) { next[npart] = activeset; activeset = npart; }
            touched[ii] = 0;
          }
        }
        refinePartitions(compar);
      }
      if (atoms[partition].index != oldPart) --i;
    }
  };

  for (int i = 0; i < nAts; ++i) { atoms[i].index = 0; mem[i] = i; count[i] = 0; }
  count[0] = nAts;
  useNbrs = true;
  activatePartitions();
  refinePartitions(ftor);
  bool ties = false;
  for (int i = 0; i < nAts; ++i) if (!count[i]) ties = true;
  if (ties) { activatePartitions(); refinePartitions(chiralityFtor); }
  ties = false;
  int symRingAtoms = 0, ringAtoms = 0;
  bool branchingRingAtom = false;
  for (int i = 0; i < nAts; ++i) {
    int oi = mem[i];
    if (m.atoms[oi].rings) {
      if (count[oi] > 2) symRingAtoms += count[oi];
      ++ringAtoms;
      if (m.atoms[oi].rings > 1 && count[oi] > 1) branchingRingAtom = true;
    }
    if (!count[i]) ties = true;
  }
  if (ties && ringAtoms > 0 && static_cast<float>(symRingAtoms) / ringAtoms > 0.5 && branchingRingAtom) {
    compareRingAtomsConcerningNumNeighbors(atoms, nAts, inRing);
    activatePartitions();
    refinePartitions(symmetryFtor);
  }
  breakTies(ftor);
  std::vector<int> res(nAts);
  for (int i = 0; i < nAts; ++i) res[mem[i]] = atoms[mem[i]].index;
  return res;
}

}  // namespace canon

struct CanonRanks { std::vector<int> ranks; std::vector<std::string> heavyAtomNames; int heavyCount = 0; };
// canonicalRankAtoms (canon-rank.js): every atom's rank over Chem.AddHs(Chem.MolFromSmiles(smiles)), and each heavy
// atom's name SYMBOL + (rank + 1) in SMILES order
inline CanonRanks canonicalRankAtoms(const std::string& smiles) {
  canon::View view = canon::rdkitView(smiles);
  CanonRanks out;
  out.ranks = canon::rankMolAtoms(view);
  out.heavyCount = view.heavyCount;
  const auto& symbols = elementSymbols();
  for (size_t i = 0; i < view.m.atoms.size(); ++i) {
    int e = view.m.atoms[i].element;
    if (e == 1) continue;
    out.heavyAtomNames.push_back(upper(e >= 1 && e <= (int)symbols.size() ? symbols[e - 1] : "X") + std::to_string(out.ranks[i] + 1));
  }
  return out;
}

// rdkitBondOrders (rdkit-view.js): each bond 4 where RDKit's aromaticity makes it AROMATIC, else its Kekule order
inline std::vector<int> rdkitBondOrders(const Graph& g) {
  canon::RMolecule m = canon::rdkitMolecule(g);
  std::vector<int> out;
  for (size_t k = 0; k < g.bonds.size(); ++k)
    out.push_back(m.bonds[m.rdOf[k]].type == canon::AROMATIC ? 4 : (int)jsmath::round(g.bonds[k].order));
  return out;
}

}  // namespace lf::chem
