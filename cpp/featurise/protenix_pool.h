// Protenix-2's MSA as genuine Protenix builds it (protenix/data/msa/msa_featurizer.py FeatureAssemblyLine and
// msa_utils.py MSAPairingEngine, its inference config msa_pair_as_unpair True), row for row. The port gave it AlphaFold
// 3's pool with ColabFold's row pairing; Protenix pairs by SPECIES read from the description - a UniProt entry name or a
// ColabFold UniRef100 header's taxon (`UniRef100_UPI0022EC9A89_9606/`) - so on CASP17 9yw4 only 573 of its 2,791 paired
// rows were the port's.
//
//   each protein chain: its unpaired MSA is its paired rows then its unpaired ones, deduplicated ignoring insertions
//     (msa_pair_as_unpair); a chain of 4 residues or fewer reads none. The profile (32 classes, gap its own) and the
//     deletion mean are over that block
//   more than one unique protein sequence: the paired MSAs (as given) paired by species - species in more chains
//     first, at most 600 a species (the fewest any chain has), each count's rows ranked by the float32 sum of the log
//     row indices (numpy's float32 log and pairwise sum, reproduced), equal ranks in their order; numpy's argsort (an
//     unstable introsort) on the species, reproduced; the query first;
//     8,192 at most - then each chain's unpaired rows equal to one of its paired rows dropped, and paired rows all gap
//     over the chains dropped
//   crop: paired to 8,192, unpaired to 16,384 less the paired; stacked side by side, row k beside row k; the paired rows
//     first. A non-protein chain's rows that are all gap in its columns read its query
// Its codes are mapped to AlphaFold 3's (gap 21; RNA 22-25; both nucleic unknowns 30); the profile likewise.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "featurise.h"

namespace lf {

// numpy's generic aquicksort (npysort quicksort.cpp; heapsort past its depth limit) over a comparator: the argsort of
// an object array (the species strings)
template <class Less>
inline void pxAheapsort(Less less, std::vector<long>& a, long lo, long n) {
  auto at = [&](long i) -> long& { return a[lo + i - 1]; };
  for (long l = n >> 1; l > 0; --l) {
    long tmp = at(l), i = l, j = l << 1;
    while (j <= n) {
      if (j < n && less(at(j), at(j + 1))) ++j;
      if (less(tmp, at(j))) { at(i) = at(j); i = j; j += j; } else break;
    }
    at(i) = tmp;
  }
  for (; n > 1;) {
    long tmp = at(n); at(n) = at(1); --n;
    long i = 1, j = 2;
    while (j <= n) {
      if (j < n && less(at(j), at(j + 1))) ++j;
      if (less(tmp, at(j))) { at(i) = at(j); i = j; j += j; } else break;
    }
    at(i) = tmp;
  }
}
template <class Less>
inline std::vector<long> pxArgsort(long num, Less less) {
  std::vector<long> a(num);
  for (long i = 0; i < num; ++i) a[i] = i;
  if (num < 2) return a;
  int cdepth = 0;
  for (long n = num; n > 1; n >>= 1) ++cdepth;
  cdepth *= 2;
  long pl = 0, pr = num - 1;
  std::vector<long> stack; std::vector<int> depth;
  for (;;) {
    if (cdepth < 0) {
      pxAheapsort(less, a, pl, pr - pl + 1);
    } else {
      while (pr - pl > 15) {
        long pm = pl + ((pr - pl) >> 1);
        if (less(a[pm], a[pl])) std::swap(a[pm], a[pl]);
        if (less(a[pr], a[pm])) std::swap(a[pr], a[pm]);
        if (less(a[pm], a[pl])) std::swap(a[pm], a[pl]);
        const long vp = a[pm];
        long pi = pl, pj = pr - 1;
        std::swap(a[pm], a[pj]);
        for (;;) {
          do ++pi; while (less(a[pi], vp));
          do --pj; while (less(vp, a[pj]));
          if (pi >= pj) break;
          std::swap(a[pi], a[pj]);
        }
        std::swap(a[pi], a[pr - 1]);
        if (pi - pl < pr - pi) { stack.push_back(pi + 1); stack.push_back(pr); pr = pi - 1; }
        else { stack.push_back(pl); stack.push_back(pi - 1); pl = pi + 1; }
        depth.push_back(--cdepth);
      }
      for (long pi = pl + 1; pi <= pr; ++pi) {
        long vi = a[pi]; long pj = pi;
        while (pj > pl && less(vi, a[pj - 1])) { a[pj] = a[pj - 1]; --pj; }
        a[pj] = vi;
      }
    }
    if (stack.empty()) break;
    pr = stack.back(); stack.pop_back(); pl = stack.back(); stack.pop_back(); cdepth = depth.back(); depth.pop_back();
  }
  return a;
}

// numpy 2.x's float32 log on an x86 CPU with AVX2 + FMA (loops_exponent_log.dispatch.c.src simd_log_FLOAT): the
// mantissa in [sqrt(1/2), sqrt(2)), a 5/5 rational polynomial by fused multiply-adds, plus the exponent's ln 2 - held
// bit for bit to numpy over every integer to 70,000 and 200,000 random floats. glibc's logf differs on 461 of the row
// indices Protenix ranks by, which flips its near-tied rows (positive normal x only)
inline float npLogf(float x) {
  uint32_t u; std::memcpy(&u, &x, 4);
  float e = (float)((int)((u >> 23) & 0xff) - 126);
  uint32_t m = (u & 0x7fffffu) | (126u << 23); float y; std::memcpy(&y, &m, 4);
  if (y <= 0.707106781186547524401f) { y = y + y; e = e - 1.0f; }
  y = y - 1.0f;
  float num = std::fmaf(2.589979117907922693523e-02f, y, 3.808837741388407920751e-01f);
  num = std::fmaf(num, y, 1.480000633576506585156e+00f); num = std::fmaf(num, y, 2.112677543073053063722e+00f);
  num = std::fmaf(num, y, 9.999999999999998702752e-01f); num = std::fmaf(num, y, 0.0f);
  float den = std::fmaf(5.875095403124574342950e-03f, y, 1.546476374983906719538e-01f);
  den = std::fmaf(den, y, 9.864942958519418960339e-01f); den = std::fmaf(den, y, 2.453006071784736363091e+00f);
  den = std::fmaf(den, y, 2.612677543073109236779e+00f); den = std::fmaf(den, y, 1.0f);
  return std::fmaf(e, 0.693147180559945309417232121458176568f, num / den);
}
// numpy's float32 pairwise sum (an axis reduction: a plain loop below 8, eight accumulators to 128, halves past it)
inline float npPairwiseSum(const float* a, long n) {
  if (n < 8) { float r = 0.f; for (long i = 0; i < n; ++i) r += a[i]; return r; }
  if (n <= 128) {
    float r[8]; for (int j = 0; j < 8; ++j) r[j] = a[j];
    long i = 8;
    for (; i < n - (n % 8); i += 8) for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  long n2 = n / 2; n2 -= n2 % 8;
  return npPairwiseSum(a, n2) + npPairwiseSum(a + n2, n - n2);
}

struct PxMsa { std::vector<std::string> seqs, descs; };

// protenix/data/tools/common.py parse_fasta: lines stripped, blank and '#' lines skipped
inline PxMsa pxParse(const std::string& text) {
  PxMsa m;
  size_t at = 0;
  while (at <= text.size()) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(at, end - at);
    size_t a = line.find_first_not_of(" \t\r\f\v"), z = line.find_last_not_of(" \t\r\f\v");
    line = a == std::string::npos ? "" : line.substr(a, z - a + 1);
    at = end + 1;
    if (line.empty() || line[0] == '#') continue;
    if (line[0] == '>') { m.descs.push_back(line.substr(1)); m.seqs.push_back(""); }
    else if (!m.seqs.empty()) m.seqs.back() += line;
  }
  return m;
}
// RawMsa._deduplicate_sequences: a sequence repeating an earlier one, lower-case letters aside, goes
inline PxMsa pxDedup(const PxMsa& m) {
  PxMsa out; std::set<std::string> seen;
  for (size_t i = 0; i < m.seqs.size(); ++i) {
    std::string key;
    for (char c : m.seqs[i]) if (!(c >= 'a' && c <= 'z')) key += c;
    if (seen.insert(key).second) { out.seqs.push_back(m.seqs[i]); out.descs.push_back(m.descs[i]); }
  }
  return out;
}
// MSAPairingEngine.get_species_ids
inline std::string pxSpecies(std::string d) {
  static const std::regex uniprot("(?:tr|sp)\\|[A-Z0-9]{6,10}(?:_\\d+)?\\|(?:[A-Z0-9]{1,10}_)([A-Z0-9]{1,5})");
  static const std::regex uniref("UniRef100_[^_]+_([^_/]+)");
  size_t a = d.find_first_not_of(" \t\r\n\f\v"), z = d.find_last_not_of(" \t\r\n\f\v");
  d = a == std::string::npos ? "" : d.substr(a, z - a + 1);
  std::smatch m;
  if (std::regex_search(d, m, uniprot, std::regex_constants::match_continuous)) return m[1].str();
  if (std::regex_search(d, m, uniref, std::regex_constants::match_continuous)) return m[1].str();
  return "";
}
// Protenix's codes (STD_RESIDUES_WITH_GAP: 20 amino acids, UNK 20, RNA A G C U N 21-25, DNA 26-30, gap 31)
inline int pxCode(char c, const std::string& kind) {
  if (c == '-') return 31;
  if (kind == "rna") { switch (c) { case 'A': return 21; case 'G': return 22; case 'C': return 23; case 'U': return 24; case 'N': return 25; } return -1; }
  if (kind == "dna") { switch (c) { case 'A': return 26; case 'G': return 27; case 'C': return 28; case 'T': return 29; case 'N': return 30; } return -1; }
  static const std::string AA = "ARNDCQEGHILKMFPSTWYV";
  switch (c) { case 'B': return 3; case 'Z': return 6; case 'U': return 4; case 'J': case 'O': case 'X': return 20; }
  size_t k = AA.find(c);
  return k == std::string::npos ? -1 : (int)k;
}
inline int pxToAf3(int c) {           // Protenix's class -> AlphaFold 3's (both nucleic unknowns read N, 30)
  static const int map[32] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20, 22,23,24,25,30, 26,27,28,29,30, 21};
  return c >= 0 && c < 32 ? map[c] : 21;
}
struct PxFeat { int rows = 0, cols = 0; std::vector<int> msa, del; std::vector<std::string> species; };
// RawMsa.featurize (MSACore.sequences_to_array): the columns the query's mapped characters make; anything unmapped an
// insertion, counted before the next column
inline PxFeat pxFeaturize(const PxMsa& m, const std::string& kind) {
  PxFeat f;
  f.rows = (int)m.seqs.size();
  for (char c : m.seqs[0]) if (pxCode(c, kind) >= 0) ++f.cols;
  f.msa.assign((size_t)f.rows * f.cols, 0); f.del.assign((size_t)f.rows * f.cols, 0);
  for (int r = 0; r < f.rows; ++r) {
    int col = 0, ins = 0;
    for (char c : m.seqs[r]) {
      const int v = c >= 0 ? pxCode(c, kind) : -1;
      if (v < 0) { ++ins; continue; }
      if (col < f.cols) { f.msa[(size_t)r * f.cols + col] = v; f.del[(size_t)r * f.cols + col] = ins; }
      ++col; ins = 0;
    }
    f.species.push_back(pxSpecies(m.descs[r]));
  }
  return f;
}

struct PxChain { std::string sequence, kind, paired, unpaired; };

// replaces the batch's MSA with Protenix's; `chains` one per fold chain (polymer chains in order). False, the batch
// untouched, when no protein chain has an alignment
inline bool applyProtenixMsa(Batch& b, const std::vector<PxChain>& chains) {
  const int T = b.tokens, C = (int)chains.size();
  bool any = false;
  for (auto& c : chains) if (c.kind == "protein" && (pxParse(c.unpaired).seqs.size() > 1 || pxParse(c.paired).seqs.size() > 1)) any = true;
  if (!any) return false;
  std::set<std::string> uniqueProteins;
  for (auto& c : chains) if (c.kind == "protein") uniqueProteins.insert(c.sequence);
  const bool needPairing = uniqueProteins.size() > 1;
  const int MAX = 16384, MAXP = MAX / 2, PER_SPECIES = 600;
  // 1. each chain's unpaired (paired rows in it) and paired MSAs, featurised; the profile and deletion mean
  std::vector<PxFeat> up(C), pp(C);
  std::vector<std::vector<double>> prof(C); std::vector<std::vector<double>> delMean(C);
  for (int c = 0; c < C; ++c) {
    const auto& ch = chains[c];
    const bool polymer = ch.kind == "protein" || ch.kind == "rna" || ch.kind == "dna";
    const bool skip = !polymer || (int)ch.sequence.size() <= 4;
    std::string u = ch.unpaired, p = ch.paired;
    if (ch.kind == "protein" && !p.empty()) {                    // msa_pair_as_unpair
      PxMsa joined = pxDedup(pxParse(p + (p.back() == '\n' ? "" : "\n") + u));
      u.clear();
      for (size_t i = 0; i < joined.seqs.size(); ++i) u += ">" + joined.descs[i] + "\n" + joined.seqs[i] + "\n";
    }
    auto withQuery = [&](PxMsa m) { if (m.seqs.empty()) { m.seqs = {ch.sequence}; m.descs = {"Original query"}; } return m; };
    const std::string kind = polymer ? ch.kind : "protein";
    PxMsa um = withQuery(pxDedup(pxParse(!skip && (ch.kind == "protein" || ch.kind == "rna") ? u : "")));
    PxMsa pm = withQuery(pxParse(!skip && needPairing && ch.kind == "protein" ? p : ""));
    up[c] = pxFeaturize(um, kind); pp[c] = pxFeaturize(pm, kind);
    const int L = up[c].cols;
    prof[c].assign((size_t)L * 32, 0); delMean[c].assign(L, 0);
    for (int r = 0; r < up[c].rows; ++r)
      for (int k = 0; k < L; ++k) { prof[c][(size_t)k * 32 + up[c].msa[(size_t)r * L + k]] += 1; delMean[c][k] += up[c].del[(size_t)r * L + k]; }
    for (auto& v : prof[c]) v /= up[c].rows;
    for (auto& v : delMean[c]) v /= up[c].rows;
  }
  // 2. pairing by species, then the unpaired rows a paired row repeats dropped
  std::vector<std::vector<int>> pairedRows(C);        // rows of pp[c] the paired block takes (-1: padding)
  for (int c = 0; c < C; ++c) for (int r = 0; r < pp[c].rows; ++r) pairedRows[c].push_back(r);
  if (needPairing) {
    std::vector<std::map<std::string, std::vector<long>>> speciesRows(C);
    std::vector<std::string> speciesOrder; std::map<std::string, int> speciesChains, speciesMin;
    for (int c = 0; c < C; ++c) {
      const auto& ids = pp[c].species;
      if (ids.empty() || (ids.size() == 1 && ids[0].empty())) continue;
      auto order = pxArgsort((long)ids.size(), [&](long x, long y) { return ids[x] < ids[y]; });
      std::vector<std::string> uniq;
      for (long i : order) {
        if (uniq.empty() || uniq.back() != ids[i]) uniq.push_back(ids[i]);
        speciesRows[c][ids[i]].push_back(i);
      }
      for (auto& s : uniq) {
        if (!speciesChains.count(s)) speciesOrder.push_back(s);
        ++speciesChains[s];
        const int n = (int)speciesRows[c][s].size();
        speciesMin[s] = std::min(speciesMin.count(s) ? speciesMin[s] : PER_SPECIES, n);
      }
    }
    std::map<int, std::vector<std::string>, std::greater<int>> byCount;
    for (auto& s : speciesOrder) if (!s.empty() && speciesChains[s] > 1) byCount[speciesChains[s]].push_back(s);
    std::vector<std::vector<int>> rows{std::vector<int>(C, 0)};
    long total = 0;
    for (auto& [count, all] : byCount) {
      std::vector<std::vector<int>> block;
      for (auto& s : all) {
        const int n = speciesMin[s];
        for (int k = 0; k < n; ++k) {
          std::vector<int> row(C, -1);
          for (int c = 0; c < C; ++c) { auto it = speciesRows[c].find(s); if (it != speciesRows[c].end()) row[c] = (int)it->second[k]; }
          block.push_back(row);
        }
      }
      std::vector<float> rank(block.size());
      for (size_t i = 0; i < block.size(); ++i) {
        std::vector<float> logs;
        for (int v : block[i]) logs.push_back(npLogf(std::fabs((float)v) + 1e-10f));
        rank[i] = npPairwiseSum(logs.data(), (long)logs.size());
      }
      // (rows of EQUAL rank keep their order: numpy breaks a float32 tie however its SIMD sort lands - x86 AVX2 and
      // aarch64 disagree in 2,113 of 2,149 places on one tied array - so genuine Protenix has no one answer there)
      std::vector<long> order(block.size());
      for (size_t i = 0; i < order.size(); ++i) order[i] = (long)i;
      std::stable_sort(order.begin(), order.end(), [&](long x, long y) { return rank[x] < rank[y]; });
      for (long i : order) rows.push_back(block[i]);
      total += (long)block.size();
      if (total >= MAXP) break;
    }
    if ((int)rows.size() > MAXP) rows.resize(MAXP);
    for (int c = 0; c < C; ++c) { pairedRows[c].clear(); for (auto& r : rows) pairedRows[c].push_back(r[c]); }
  }
  auto pairedCell = [&](int c, int i, int k, bool del) {    // row i of chain c's paired block, column k
    const int r = pairedRows[c][i];
    if (r < 0) return del ? 0 : 31;
    return del ? pp[c].del[(size_t)r * pp[c].cols + k] : pp[c].msa[(size_t)r * pp[c].cols + k];
  };
  std::vector<std::vector<int>> unpairedKeep(C);
  for (int c = 0; c < C; ++c) {
    const int L = up[c].cols;
    std::set<std::vector<int>> seen;
    if (needPairing)
      for (size_t i = 0; i < pairedRows[c].size(); ++i) {
        std::vector<int> row(L); for (int k = 0; k < L; ++k) row[k] = pairedCell(c, (int)i, k, false); seen.insert(row);
      }
    for (int r = 0; r < up[c].rows; ++r) {
      std::vector<int> row(up[c].msa.begin() + (size_t)r * L, up[c].msa.begin() + (size_t)(r + 1) * L);
      if (!needPairing || !seen.count(row)) unpairedKeep[c].push_back(r);
    }
  }
  // 3. paired rows all gap over the chains go
  std::vector<int> keepPaired;
  for (size_t i = 0; i < pairedRows[0].size(); ++i) {
    bool gaps = true;
    for (int c = 0; c < C && gaps; ++c) for (int k = 0; k < pp[c].cols && gaps; ++k) gaps = pairedCell(c, (int)i, k, false) == 31;
    if (!gaps) keepPaired.push_back((int)i);
  }
  // 4. the crop and the stack
  int maxP = 0, maxU = 0;
  std::vector<int> us(C);
  const int ps = std::min((int)keepPaired.size(), MAXP);
  for (int c = 0; c < C; ++c) { us[c] = std::max(0, std::min((int)unpairedKeep[c].size(), MAX - ps)); maxU = std::max(maxU, us[c]); }
  maxP = ps;
  const int R = maxP + maxU;
  // each token's chain and column (the batch's polymer chains in order: asym c + 1)
  std::vector<int> chainOf(T, -1), colOf(T, -1);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0 && b.asymId[t] >= 1 && b.asymId[t] <= C && t < (int)b.residueOfToken.size()
                                   && b.residueOfToken[t] >= 0) { chainOf[t] = b.asymId[t] - 1; colOf[t] = b.residueIndex[t] - 1; }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  std::vector<int8_t> msa((size_t)R * T, MSA_GAP); std::vector<uint8_t> del((size_t)R * T, 0);
  auto readsMsa = [&](int c) { return chains[c].kind == "protein" || chains[c].kind == "rna"; };
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    msa[t] = query[t];
    if (!(c >= 0 && k >= 0 && k < up[c].cols && readsMsa(c))) continue;
    for (int r = 0; r < R; ++r) {
      const size_t at = (size_t)r * T + t;
      int code = 31, d = 0;
      if (r < maxP) { code = pairedCell(c, keepPaired[r], k, false); d = pairedCell(c, keepPaired[r], k, true); }
      else if (r - maxP < us[c]) {
        const int row = unpairedKeep[c][r - maxP];
        code = up[c].msa[(size_t)row * up[c].cols + k]; d = up[c].del[(size_t)row * up[c].cols + k];
      }
      msa[at] = r == 0 ? query[t] : (int8_t)pxToAf3(code); del[at] = (uint8_t)std::min(d, 127);
    }
  }
  // Protenix's patch: a non-protein chain's rows that are all gap in its columns read its query (a ligand's and a DNA
  // chain's every row; an RNA chain's past its alignment)
  std::map<int, std::vector<int>> tokensOfChain;
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) tokensOfChain[b.asymId[t]].push_back(t);
  for (auto& [asym, toks] : tokensOfChain) {
    const int c = asym - 1;
    if (c >= 0 && c < C && chains[c].kind == "protein") continue;
    for (int r = 1; r < R; ++r) {
      bool gaps = true;
      for (int t : toks) if (msa[(size_t)r * T + t] != MSA_GAP) { gaps = false; break; }
      if (gaps) for (int t : toks) msa[(size_t)r * T + t] = query[t];
    }
  }
  b.sequences = R; b.msa = std::move(msa); b.deletionMatrix = std::move(del);
  b.msaMask.assign((size_t)R * T, 1);
  for (int t = 0; t < T; ++t) if (!(b.seqMask[t] > 0)) for (int r = 0; r < R; ++r) b.msaMask[(size_t)r * T + t] = 0;
  b.pairedRows = maxP;
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    if (c < 0 || k < 0 || k >= up[c].cols || !(chains[c].kind == "protein" || chains[c].kind == "rna")) continue;
    std::vector<double> acc(RESTYPES, 0.0);
    for (int j = 0; j < 32; ++j) acc[pxToAf3(j)] += prof[c][(size_t)k * 32 + j];
    for (int j = 0; j < RESTYPES; ++j) b.profile[(size_t)t * RESTYPES + j] = (float)acc[j];
    b.deletionMean[t] = (float)delMean[c][k];
  }
  return true;
}

}  // namespace lf
