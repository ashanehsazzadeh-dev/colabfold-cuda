// Boltz-2's MSA as genuine Boltz-2 2.2.1 builds it from a ColabFold-style search, row for row, and its per-cell
// msa_paired - the input that tells the model a species pairing from a row merely laid beside another chain's. The port
// read AlphaFold 3's pool and set msa_paired on the query row alone (af3-any-model's simplification: "an unpaired MSA,
// which is all this codebase builds"), so every species-paired row of a complex read 0.
//
//   main.py compute_msa: each chain's CSV is its paired rows that are not all gaps (at most 8,192), keyed by their
//     index in the paired a3m (the query 0), then its unpaired rows - without the query when there are paired ones -
//     keyed -1, to 16,384 rows in all
//   parse/csv.py parse_csv: a sequence seen before (gaps removed, upper-cased) skipped; at most 8,192 (--max_msa_seqs)
//   featurizerv2.py construct_paired_msa: rows sharing a key across chains are laid side by side - only keys at least
//     two chains' rows carry, those covering the most chains first (a stable sort), each key's rows rolled over to its
//     deepest chain - msa_paired 1 for the chains the key holds; a chain the key lacks takes its next unused sequence
//     (msa_paired 0), or a gap once it has none; then every chain's unused sequences side by side to 16,384 rows.
//     Its `visited` set never matches ({(c, s) for c, items ... for s in items} holds (chain, (chain, seq)) pairs), so a
//     paired sequence comes round again in the unpaired rows, as in AlphaFold 3's pool. The query row is msa_paired 1
//     on every chain; a chain without an alignment (a ligand, nucleic, a protein with none) its query, then gaps
//   prepare_msa_arrays: every cell's mask on; NO deletion survives - its deletion mapping reassigns the array it
//     slices (chain_deletions = chain_deletions[del_start:del_end]), and the first slice, the query's, is empty
//   process_msa_features: the profile over every row; the deletion mean (of pi/2 arctan(d/3)) is zero.
// Its MSA module then reads 1,024 rows drawn at random (subsample_msa), which the trunk's draw does: the flag rides in
// each cell (msaPacked bit 17) so a pass's rows carry their own.
#pragma once
#include <algorithm>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"   // (chaiFasta: the a3m records; chaiTokenise in chai_msa.h is the same alphabet)

namespace lf {

struct BoltzSeq { int key; std::vector<int> tokens, deletions; };

// one chain's sequences as parse_csv leaves them, from its paired and unpaired a3m (compute_msa's CSV, then parse_csv)
// (maxSeqs: parse_csv's --max_msa_seqs - Boltz-2's 8,192, IntelliFold-2's run_intellifold.py 16,384)
inline std::vector<BoltzSeq> boltzChainMsa(const std::string& paired, const std::string& unpaired, size_t maxSeqs = 8192) {
  auto P = chaiFasta(paired), U = chaiFasta(unpaired);
  if (P.size() > 8192) P.resize(8192);
  std::vector<std::pair<int, std::string>> csv;     // (key, sequence)
  for (size_t i = 0; i < P.size(); ++i) {
    bool gaps = true;
    for (char c : P[i].second) if (c != '-') { gaps = false; break; }
    if (!gaps) csv.push_back({(int)i, P[i].second});
  }
  const size_t havePaired = csv.size();
  std::vector<std::string> un;
  for (auto& r : U) un.push_back(r.second);
  if (un.size() > 16384 - havePaired) un.resize(16384 - havePaired);
  if (havePaired && !un.empty()) un.erase(un.begin());
  for (auto& s : un) csv.push_back({-1, s});
  std::set<std::string> visited;
  std::vector<BoltzSeq> out;
  for (auto& [key, raw] : csv) {
    std::string line;
    { size_t a = raw.find_first_not_of(" \t\r"), z = raw.find_last_not_of(" \t\r");
      line = a == std::string::npos ? "" : raw.substr(a, z - a + 1); }
    if (line.empty()) continue;
    std::string flat;
    for (char c : line) if (c != '-') flat += (char)std::toupper((unsigned char)c);
    if (!visited.insert(flat).second) continue;
    ChaiRow row = chaiTokenise(line);
    out.push_back({key, row.tokens, row.deletions});
    if (out.size() >= maxSeqs) break;
  }
  return out;
}

// replaces the batch's MSA with Boltz-2's joined rows (b.msaPaired per cell, packed with them); `msas` one per fold
// chain (polymer chains in order; a chain with none, empty). False, the batch untouched, when no chain has an alignment
// if2: IntelliFold-2's fork of the same featuriser (intellifold/data/feature/featurizer.py): every sequence keeps its own
// deletions (its mapping slices each sequence's own), the query row stays the featuriser's (no UNK on a ligand), the
// profile and the deletion mean (raw counts) are each chain's own over the first rows its own sequence count covers
// (prepare_msa_arrays msa_valid_depths), and its model reads no msa_paired
inline bool applyBoltzMsa(Batch& b, const std::vector<std::vector<BoltzSeq>>& msas, bool if2 = false) {
  bool any = false;
  for (auto& m : msas) if (m.size() > 1) any = true;
  if (!any) return false;
  const int T = b.tokens;
  // the chains, in token order (Boltz's unique asym ids), each with its sequences (a chain without: its query alone)
  std::vector<int> chainIds;
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0 && std::find(chainIds.begin(), chainIds.end(), b.asymId[t]) == chainIds.end())
    chainIds.push_back(b.asymId[t]);
  std::sort(chainIds.begin(), chainIds.end());
  const int C = (int)chainIds.size();
  std::vector<int> depth(C, 1);
  std::vector<const std::vector<BoltzSeq>*> msa(C, nullptr);
  for (int c = 0; c < C; ++c) {
    const int idx = chainIds[c] - 1;
    if (idx >= 0 && idx < (int)msas.size() && !msas[idx].empty()) { msa[c] = &msas[idx]; depth[c] = (int)msas[idx].size(); }
  }
  // taxonomy_map: key -> (chain, seq), in the order first met; kept where two or more sequences carry it
  std::vector<int> keyOrder; std::map<int, std::vector<std::pair<int, int>>> taxa;
  for (int c = 0; c < C; ++c) {
    if (!msa[c]) continue;
    for (int s = 0; s < depth[c]; ++s) {
      const int key = (*msa[c])[s].key;
      if (key == -1) continue;
      if (!taxa.count(key)) keyOrder.push_back(key);
      taxa[key].push_back({c, s});
    }
  }
  std::vector<int> kept;
  for (int k : keyOrder) if (taxa[k].size() > 1) kept.push_back(k);
  auto chainsOf = [&](int k) { std::set<int> s; for (auto& p : taxa[k]) s.insert(p.first); return s.size(); };
  std::stable_sort(kept.begin(), kept.end(), [&](int a, int b2) { return chainsOf(a) > chainsOf(b2); });
  std::vector<std::deque<int>> available(C);
  for (int c = 0; c < C; ++c) for (int s = 1; s < depth[c]; ++s) available[c].push_back(s);
  const size_t MAX_PAIRS = 8192, MAX_TOTAL = 16384;
  std::vector<std::vector<int>> pairing{std::vector<int>(C, 0)}, flag{std::vector<int>(C, 1)};
  for (int k : kept) {
    std::map<int, std::vector<int>> occ;       // chain -> its sequences under the key (std::map: chain order, as Boltz's dict)
    std::vector<int> occOrder;
    for (auto& [c, s] : taxa[k]) { if (!occ.count(c)) occOrder.push_back(c); occ[c].push_back(s); }
    size_t most = 0; for (auto& [c, v] : occ) most = std::max(most, v.size());
    for (size_t i = 0; i < most; ++i) {
      std::vector<int> row(C, -2), f(C, 0);
      for (int c : occOrder) { row[c] = occ[c][i % occ[c].size()]; f[c] = 1; }
      for (int c = 0; c < C; ++c) if (row[c] == -2) {
        if (!available[c].empty()) { row[c] = available[c].front(); available[c].pop_front(); } else row[c] = -1;
      }
      pairing.push_back(row); flag.push_back(f);
      if (pairing.size() >= MAX_PAIRS) break;
    }
    if (pairing.size() >= MAX_PAIRS) break;
  }
  size_t left = 0; for (auto& a : available) left = std::max(left, a.size());
  const size_t unpairedRows = std::min(MAX_TOTAL - std::min(MAX_TOTAL, pairing.size()), left);   // (once, as Boltz's range)
  for (size_t r = 0; r < unpairedRows; ++r) {
    std::vector<int> row(C, -1);
    for (int c = 0; c < C; ++c) if (!available[c].empty()) { row[c] = available[c].front(); available[c].pop_front(); }
    pairing.push_back(row); flag.push_back(std::vector<int>(C, 0));
    if (pairing.size() >= MAX_TOTAL) break;
  }
  if (pairing.size() > MAX_TOTAL) { pairing.resize(MAX_TOTAL); flag.resize(MAX_TOTAL); }
  // the cells: each token's chain and residue column; the query row the batch's own (a ligand's UNK); a chain without
  // an alignment its query and then gaps
  const int R = (int)pairing.size();
  std::vector<int> chainOf(T, -1);
  for (int t = 0; t < T; ++t) {
    auto it = std::find(chainIds.begin(), chainIds.end(), b.asymId[t]);
    if (it != chainIds.end()) chainOf[t] = (int)(it - chainIds.begin());
  }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  if (!if2) for (int t = 0; t < T; ++t) if (t < (int)b.isLigand.size() && b.isLigand[t] && b.seqMask[t] > 0) query[t] = 20;
  b.sequences = R;
  b.msa.assign((size_t)R * T, MSA_GAP);
  b.msaMask.assign((size_t)R * T, 0);
  b.deletionMatrix.assign((size_t)R * T, 0);
  b.msaPaired.assign((size_t)R * T, 0);
  for (int r = 0; r < R; ++r)
    for (int t = 0; t < T; ++t) {
      const int c = chainOf[t];
      if (c < 0 || !(b.seqMask[t] > 0)) continue;
      const size_t at = (size_t)r * T + t;
      b.msaMask[at] = 1;
      b.msaPaired[at] = flag[r][c];
      const int s = pairing[r][c];
      if (r == 0) { b.msa[at] = query[t]; continue; }
      if (s < 0 || !msa[c]) continue;
      const auto& tok = (*msa[c])[s].tokens;
      const int col = b.residueIndex[t] - 1;
      if (col >= 0 && col < (int)tok.size()) {
        b.msa[at] = (int8_t)tok[col];
        if (if2) b.deletionMatrix[at] = (uint8_t)std::min((*msa[c])[s].deletions[col], 255);
      }
    }
  b.msaPairedBits = !if2;
  if (if2) b.msaPaired.clear();
  b.pairedRows = 0;
  if (if2) {
    for (int t = 0; t < T; ++t) {
      const int c = chainOf[t];
      if (c < 0) continue;
      const int rows = std::min(depth[c], R);
      std::vector<double> counts(RESTYPES, 0.0); double del = 0;
      for (int r = 0; r < rows; ++r) {
        int v = b.msa[(size_t)r * T + t]; if (v >= 0 && v < RESTYPES) counts[v] += 1;
        del += b.deletionMatrix[(size_t)r * T + t];
      }
      for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)(counts[k] / rows);
      b.deletionMean[t] = (float)(del / rows);
    }
    return true;
  }
  // the profile over every row (a one-hot mean, the gap its own class); the deletion mean zero
  for (int t = 0; t < T; ++t) {
    std::vector<double> counts(RESTYPES, 0.0);
    for (int r = 0; r < R; ++r) { int v = b.msa[(size_t)r * T + t]; if (v >= 0 && v < RESTYPES) counts[v] += 1; }
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)(counts[k] / R);
    b.deletionMean[t] = 0.f;
  }
  return true;
}

}  // namespace lf
