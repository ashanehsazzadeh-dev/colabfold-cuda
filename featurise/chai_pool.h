// chai-1's MSA rows as genuine chai-lab 0.6.1 assembles them, row for row - not AlphaFold 3's pool with chai's
// features over it, which is what af3-any-model's _chai_msa (chai_msa.h's first version) reads, and which on CASP17
// 9oeg read 16,383 rows (7,964 species-paired, then every unpaired row, the paired ones' duplicates included) where
// chai-lab reads 11,237 (lDDT 0.45 against chai-lab's 0.58 on the identical alignments).
//
// From a per-chain table (the a3m route, chai_lab/data/parsing/msas/aligned_pqt.py merge_a3m_in_directory: the
// file's first record the query, the rest one database - uniref90 - and no pairing key; or the ColabFold-server
// route, chai_lab/data/dataset/msas/colabfold.py: the paired rows keyed by their index, then the unpaired rows not
// among them, the database by the header), chai-lab:
//   - groupby(source_database).head(quota - 1) - the groups in SORTED name order - and then sort_values by the
//     database's priority, which is numpy's argsort(kind="quicksort"): an introsort, NOT stable, so the rows of one
//     database come out permuted, deterministically (npArgsortQuick below, checked against numpy on x86 and aarch64);
//   - pairs (pair_and_merge_msas) on the (key, edit-distance rank) every chain of depth > 1 has, at most 8,192, puts
//     them first, the rest in order, cuts each chain at 16,384 rows, pads to the deepest and joins over the tokens;
//   - drops the joined rows that repeat one before them (drop_duplicates over the tokens).
// The profile is over each chain's own rows after the quota, deduplicated (load.py profile_msa). Every cell keeps its
// database and its pairing key: MSADataSource is 4 (none) on a masked cell or the query, and IsPairedMSA is a cell
// whose key is the row's first token's, on a live cell with a key. 🔴 NO JAVASCRIPT TWIN YET: LocalFold's page
// (shared/af3/featurise/chai-msa.js) still builds AF3's pool for chai-1, so the two featurisers part here.
#pragma once
#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "featurise.h"

namespace lf {

struct ChaiTableRow { std::string seq, source, key; };

// numpy's npysort quicksort.cpp aquicksort_ (and heapsort.cpp aheapsort_ past its depth limit), which pandas'
// sort_values reaches through nargsort: SMALL_QUICKSORT 15, median of three, the depth limit 2 * floor(log2 n)
inline void npAheapsort(const std::vector<int>& v, std::vector<long>& a, long lo, long n) {
  auto at = [&](long i) -> long& { return a[lo + i - 1]; };
  for (long l = n >> 1; l > 0; --l) {
    long tmp = at(l), i = l, j = l << 1;
    while (j <= n) {
      if (j < n && v[at(j)] < v[at(j + 1)]) ++j;
      if (v[tmp] < v[at(j)]) { at(i) = at(j); i = j; j += j; } else break;
    }
    at(i) = tmp;
  }
  for (; n > 1;) {
    long tmp = at(n); at(n) = at(1); --n;
    long i = 1, j = 2;
    while (j <= n) {
      if (j < n && v[at(j)] < v[at(j + 1)]) ++j;
      if (v[tmp] < v[at(j)]) { at(i) = at(j); i = j; j += j; } else break;
    }
    at(i) = tmp;
  }
}
inline std::vector<long> npArgsortQuick(const std::vector<int>& v) {
  const long num = (long)v.size();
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
      npAheapsort(v, a, pl, pr - pl + 1);
    } else {
      while (pr - pl > 15) {
        long pm = pl + ((pr - pl) >> 1);
        if (v[a[pm]] < v[a[pl]]) std::swap(a[pm], a[pl]);
        if (v[a[pr]] < v[a[pm]]) std::swap(a[pr], a[pm]);
        if (v[a[pm]] < v[a[pl]]) std::swap(a[pm], a[pl]);
        const int vp = v[a[pm]];
        long pi = pl, pj = pr - 1;
        std::swap(a[pm], a[pj]);
        for (;;) {
          do ++pi; while (v[a[pi]] < vp);
          do --pj; while (vp < v[a[pj]]);
          if (pi >= pj) break;
          std::swap(a[pi], a[pj]);
        }
        std::swap(a[pi], a[pr - 1]);
        if (pi - pl < pr - pi) { stack.push_back(pi + 1); stack.push_back(pr); pr = pi - 1; }
        else { stack.push_back(pl); stack.push_back(pi - 1); pl = pi + 1; }
        depth.push_back(--cdepth);
      }
      for (long pi = pl + 1; pi <= pr; ++pi) {
        long vi = a[pi]; int vp = v[vi]; long pj = pi;
        while (pj > pl && vp < v[a[pj - 1]]) { a[pj] = a[pj - 1]; --pj; }
        a[pj] = vi;
      }
    }
    if (stack.empty()) break;
    pr = stack.back(); stack.pop_back(); pl = stack.back(); stack.pop_back(); cdepth = depth.back(); depth.pop_back();
  }
  return a;
}

// Bio.SeqIO's fasta records: a header line, its sequence the following lines joined with their whitespace removed
inline std::vector<std::pair<std::string, std::string>> chaiFasta(const std::string& text) {
  std::vector<std::pair<std::string, std::string>> out;
  size_t at = 0;
  bool open = false;
  while (at <= text.size()) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(at, end - at);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!line.empty() && line[0] == '>') { out.push_back({line.substr(1), ""}); open = true; }
    else if (open) for (char ch : line) if (!std::isspace((unsigned char)ch)) out.back().second += ch;
    at = end + 1;
  }
  return out;
}
inline bool chaiAllGap(const std::string& s) {
  for (char c : s) if (c != '-') return false;
  return true;
}

// each chain's own a3m out of an alignment merged over the chains (chain k's `lengths[k]` columns, in order): its
// header (chaiChainHeader) and its columns with the insertions before them; a record that is only gaps in a chain is
// another chain's row and is left out of it, the first (the query) kept in all
inline std::string chaiChainHeader(const std::string& header, int chain);
// (keepGapRows: every record kept in every chain - a paired block, whose row index is its pairing key: boltz_pool.h)
inline std::vector<std::string> chaiSplitMerged(const std::string& text, const std::vector<int>& lengths,
                                                const std::vector<int>& chainIds, bool keepGapRows = false) {
  std::vector<std::string> out(lengths.size());
  auto recs = chaiFasta(text);
  for (size_t r = 0; r < recs.size(); ++r) {
    std::vector<std::string> piece(lengths.size());
    std::string pending;
    size_t chain = 0; int column = 0;
    for (char ch : recs[r].second) {
      if ((ch >= 'A' && ch <= 'Z') || ch == '-') {
        while (chain + 1 < lengths.size() && column >= lengths[chain]) { ++chain; column = 0; }
        piece[chain] += pending; pending.clear(); piece[chain] += ch; ++column;
      } else if (ch >= 'a' && ch <= 'z') pending += ch;
    }
    if (!piece.empty()) piece.back() += pending;
    for (size_t k = 0; k < lengths.size(); ++k) {
      bool gaps = true;
      for (char ch : piece[k]) if (ch != '-' && !(ch >= 'a' && ch <= 'z')) gaps = false;
      if (r > 0 && gaps && !keepGapRows) continue;
      out[k] += ">" + chaiChainHeader(recs[r].first, chainIds[k]) + "\n" + piece[k] + "\n";
    }
  }
  return out;
}

// the a3m route: one file, its first record the query and the rest `source`, no key (insert_keys_for_sources
// "uniprot" keys a uniprot file only)
inline std::vector<ChaiTableRow> chaiA3mTable(const std::string& a3m, const std::string& source = "uniref90") {
  std::vector<ChaiTableRow> t;
  auto recs = chaiFasta(a3m);
  for (size_t i = 0; i < recs.size(); ++i) t.push_back({recs[i].second, i == 0 ? "query" : source, ""});
  return t;
}
// the ColabFold-server route (colabfold.py): the paired rows that are not all gaps, keyed by their index in the
// paired a3m; then the unpaired rows after the first, neither all gaps nor among the paired ones; the database
// uniref90 for a UniRef header, else bfd_uniclust; the first row named query whatever it is (with no paired rows
// that is the first HIT - chai-lab 0.6.1 drops the query of a single-protein job, and so does this)
inline std::vector<ChaiTableRow> chaiServerTable(const std::string& paired, const std::string& unpaired) {
  std::vector<std::pair<std::string, std::string>> rows;   // header, sequence
  std::vector<std::string> keys;
  std::set<std::string> pairedSeqs;
  auto P = chaiFasta(paired);
  for (size_t i = 0; i < P.size(); ++i) {
    if (chaiAllGap(P[i].second)) continue;
    rows.push_back(P[i]); keys.push_back(std::to_string(i)); pairedSeqs.insert(P[i].second);
  }
  auto U = chaiFasta(unpaired);
  for (size_t i = 1; i < U.size(); ++i) {
    if (chaiAllGap(U[i].second) || pairedSeqs.count(U[i].second)) continue;
    rows.push_back(U[i]); keys.push_back("");
  }
  std::vector<ChaiTableRow> t;
  for (size_t i = 0; i < rows.size(); ++i)
    t.push_back({rows[i].second, i == 0 ? "query" : rows[i].first.rfind("UniRef", 0) == 0 ? "uniref90" : "bfd_uniclust",
                 keys[i]});
  return t;
}

inline int chaiPriority(const std::string& s) {
  static const std::map<std::string, int> p = {{"query", -1}, {"uniref90", 0}, {"uniprot", 1}, {"bfd_uniclust", 2},
                                               {"BFD", 3}, {"mgnify", 4}};
  auto it = p.find(s);
  return it == p.end() ? 5 : it->second;
}
inline int chaiSourceInt(const std::string& s) {   // msa_dataset_source_to_int, the query to none (chai-1)
  if (s == "bfd_uniclust") return 0;
  if (s == "mgnify") return 1;
  if (s == "uniref90") return 2;
  if (s == "uniprot") return 3;
  return 4;
}
// aligned_pqt.py parse_aligned_pqt_to_msa_context: the quota over the groups in sorted name order, then the sort
inline std::vector<ChaiTableRow> chaiParse(const std::vector<ChaiTableRow>& table) {
  static const std::map<std::string, long> quota = {{"uniref90", 10000}, {"uniprot", 50000},
                                                    {"bfd_uniclust", 1000000}, {"BFD", 5000}, {"mgnify", 5000}};
  std::map<std::string, std::vector<const ChaiTableRow*>> groups;   // (std::map: sorted by name, as groupby)
  for (auto& r : table) groups[r.source].push_back(&r);
  std::vector<const ChaiTableRow*> q;
  for (auto& g : groups) {
    auto it = quota.find(g.first);
    long take = (it == quota.end() ? 1000000 : it->second) - 1;
    for (long i = 0; i < (long)g.second.size() && i < take; ++i) q.push_back(g.second[i]);
  }
  std::vector<int> pri;
  for (auto* r : q) pri.push_back(chaiPriority(r->source));
  std::vector<ChaiTableRow> out;
  for (long i : npArgsortQuick(pri)) out.push_back(*q[i]);
  return out;
}

// one chain's MSA context over its tokens: tokens, deletions, the key's hash stand-in (an index into a shared key
// table; -1 none) and the database, row-major over `columns` (each token's residue column)
struct ChaiContext {
  int depth = 0, width = 0;
  std::vector<int> tokens, deletions, key, source;
  std::vector<char> mask;
};

// the joined MSA (pair_and_merge_msas, then drop_duplicates) and the profile's rows (each chain deduplicated)
struct ChaiJoined {
  int depth = 0;
  std::vector<int> tokens, deletions, source, paired;   // depth x tokens
  std::vector<char> mask;
};

inline ChaiJoined chaiJoin(const std::vector<ChaiContext>& chains, const std::vector<std::vector<int>>& tokenOf,
                           int tokens) {
  constexpr int PAD = 31;                    // chai's ':' (32) in this port's alphabet, whose gap 21 is chai's 31
  const long FULL_DEPTH = 16384, MAX_PAIRED = 8192;
  // prepair_ukey: (key, rank among the chain's rows with that key by edit distance to its query) -> row
  using Ukey = std::pair<int, int>;
  const Ukey QUERY{-999, -999};
  std::vector<std::map<Ukey, int>> ukeys(chains.size());
  std::vector<std::vector<Ukey>> order(chains.size());
  for (size_t c = 0; c < chains.size(); ++c) {
    const ChaiContext& m = chains[c];
    std::map<int, std::vector<std::pair<int, int>>> byKey;   // key -> (edit distance, row)
    for (int r = 1; r < m.depth; ++r) {
      int edits = 0;
      for (int k = 0; k < m.width; ++k) edits += m.tokens[(size_t)r * m.width + k] != m.tokens[k];
      byKey[m.key[(size_t)r * m.width]].push_back({edits, r});
    }
    std::map<int, Ukey> rankOf;
    for (auto& kv : byKey) {
      // torch.argsort over the edits, zipped with the rows in their own order (chai's: the argsort's VALUES, not
      // the inverse permutation, so with ties or more than one row a key the rank is the sort's index)
      std::vector<int> idx(kv.second.size());
      for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
      std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return kv.second[x].first < kv.second[y].first; });
      for (size_t i = 0; i < idx.size(); ++i) rankOf[kv.second[i].second] = {kv.first, idx[i]};
    }
    ukeys[c][QUERY] = 0; order[c].push_back(QUERY);
    for (int r = 1; r < m.depth; ++r) {
      if (m.key[(size_t)r * m.width] < 0) continue;
      Ukey u = rankOf[r];
      if (!ukeys[c].count(u)) order[c].push_back(u);
      ukeys[c][u] = r;
    }
  }
  int nMsas = 0;
  for (auto& m : chains) nMsas += m.depth > 1;
  std::map<Ukey, int> count;
  std::vector<Ukey> seen;
  for (size_t c = 0; c < chains.size(); ++c)
    for (auto& u : order[c]) { if (!count.count(u)) seen.push_back(u); ++count[u]; }
  std::vector<Ukey> selected;
  for (auto& u : seen) if (count[u] >= nMsas && (long)selected.size() < MAX_PAIRED) selected.push_back(u);
  // each chain's rows: the selected ones (a missing one a padding row), then the rest in order, cut at FULL_DEPTH
  std::vector<std::vector<int>> rows(chains.size());
  int depth = 0;
  for (size_t c = 0; c < chains.size(); ++c) {
    std::set<int> used;
    for (auto& u : selected) {
      auto it = ukeys[c].find(u);
      int r = it == ukeys[c].end() ? -1 : it->second;
      rows[c].push_back(r); used.insert(r);
    }
    for (int r = 0; r < chains[c].depth; ++r) if (!used.count(r)) rows[c].push_back(r);
    if ((long)rows[c].size() > FULL_DEPTH) rows[c].resize(FULL_DEPTH);
    depth = std::max(depth, (int)rows[c].size());
  }
  ChaiJoined j;
  std::vector<int> tok((size_t)depth * tokens, PAD), del((size_t)depth * tokens, 0), src((size_t)depth * tokens, 4),
      key((size_t)depth * tokens, -1);
  std::vector<char> mask((size_t)depth * tokens, 0);
  for (size_t c = 0; c < chains.size(); ++c) {
    const ChaiContext& m = chains[c];
    for (size_t i = 0; i < rows[c].size(); ++i) {
      int r = rows[c][i];
      if (r < 0) continue;
      for (int k = 0; k < m.width; ++k) {
        size_t at = i * tokens + tokenOf[c][k], from = (size_t)r * m.width + k;
        tok[at] = m.tokens[from]; del[at] = m.deletions[from]; src[at] = m.source[from]; key[at] = m.key[from];
        mask[at] = m.mask[from];
      }
    }
  }
  // drop_duplicates over the joined tokens: the first of each, in order
  std::set<std::vector<int>> distinct;
  for (int r = 0; r < depth; ++r) {
    std::vector<int> row(tok.begin() + (size_t)r * tokens, tok.begin() + (size_t)(r + 1) * tokens);
    if (!distinct.insert(row).second) continue;
    j.tokens.insert(j.tokens.end(), row.begin(), row.end());
    j.deletions.insert(j.deletions.end(), del.begin() + (size_t)r * tokens, del.begin() + (size_t)(r + 1) * tokens);
    j.mask.insert(j.mask.end(), mask.begin() + (size_t)r * tokens, mask.begin() + (size_t)(r + 1) * tokens);
    for (int t = 0; t < tokens; ++t) {
      size_t at = (size_t)r * tokens + t;
      // MSADataSource: the query (5) and a masked cell are none (4); IsPairedMSA: a live cell with a key that is
      // the row's first token's
      j.source.push_back(mask[at] ? src[at] : 4);
      j.paired.push_back(mask[at] && key[at] >= 0 && key[at] == key[(size_t)r * tokens] ? 1 : 0);
    }
    ++j.depth;
  }
  return j;
}

}  // namespace lf
