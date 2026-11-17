// The published weights, fetched natively - what cuda/fetch_bundles.py did, so a fold needs no Python either.
//
//   lf::fetch::model(root, "boltz2")    what a model's binary reads, by the --model name: the one table of them
//                                       (below), every port and python/localfold/worker.py going through it
//   lf::fetch::bundle(root, "af3")      a registry bundle (shared/bundles/manifests/index.js, generated into
//                                       bundles.inc): its manifest.json and every shard it names, into root/<directory>
//   lf::fetch::blob(root, "boltz2")     af3-any-model's own int8 blob (huggingface.co/sokrypton/af3-any-model, pinned
//                                       below) into root/af3am-<name>/ - the weights af3 folds the AF3 lineage with
//
// `root` is the weights directory: a command's --weights-dir, else home() below.
// Each prints "  <name>: <file> (k/n)" as a piece lands and "<name> -> <dir>" when whole (python/localfold/worker.py turns the
// first into the page's download status). 🔴 THE MANIFEST LAST: a bundle is "here" when its manifest.json is, so
// it is written only once every shard it names is, and every file lands through a `.part` renamed when whole - an
// interrupted download leaves nothing that reads as finished. One fetch a bundle at a time (flock), since the
// notebook prefetches the default model while a fold may already be asking for it.
//
// AlphaFold 3's blob is Google DeepMind's, for academic non-commercial use: it is fetched only once its terms are
// accepted - the command's --accept-model-terms=alphafold3, or a yes at a terminal's prompt.
//
// 🔴 NO LIBRARY, AS search.h: curl runs as a child, eight at a time (one connection to Hugging Face is ~21 MB/s
// from here, eight 112 - AF3's 277 MB in 2.5 s against 13.5).
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ccd.h"
#include "json.h"
#include "search.h"

namespace lf::fetch {

struct BundleEntry { std::string key, directory, remote; };
#include "bundles.inc"

// af3-any-model's int8 blobs, each at the Hugging Face commit of the revision this port reads: chai1 at its revision 3
// (relative chain/entity, DX and bond-trunk rows; uploaded at e9da26e6), boltz2 with Boltz's DN rows (ba282d31), the
// rest at the commit that added AlphaFold 3's
inline const std::string AF3_ANY_MODEL = "https://huggingface.co/sokrypton/af3-any-model/resolve/";
inline const std::string AF3_ANY_MODEL_R2 = "98f787eacd6e49cdba88e044622773a8702f03fe";   // (a blob with no .source)
struct BlobEntry { std::string name, file, commit, companion = ""; };   // (companion: a file beside it, the same commit)
inline const std::vector<BlobEntry>& blobTable() {
  static const std::string r2 = AF3_ANY_MODEL_R2, r3 = "e9da26e648c80d7127d4fe31cd41deb288eb2c3a",
                           boltzDn = "ba282d31e471ec044458e8653dcbbe22150ff346",
                           // chai1 with the trunk half of its restraint columns, for a job's pocket and contact
                           // constraints (af3-any-model PR #11; every r3 tensor unchanged, af3/src/constraints.cuh)
                           chaiRestraints = "409646dfb573f2b008a2c96537cf2d5aca82908a",
                           rf3Absent = "535beb5f1c0f3849d23dcdc9c28a3d2338173266",
                           // biohub's ESMFold2 and ESMFold2-Fast at blob convention 4 (451 s_inputs rows, DN kept),
                           // float32 - the walk's (ef2/make_walk.py) - with each one's language-model shim beside it
                           ef2c4 = "6527d516857d9006063536809505951e2c30df9f";
  static const std::vector<BlobEntry> t = {
    {"af3", "alphafold3/af3.int8.bin.zst", r2},     // (Google DeepMind's: academic, non-commercial use, terms first)
    {"chai1", "chai1/chai1.int8.bin.zst", chaiRestraints},
    {"boltz2", "boltz2/boltz2.int8.bin.zst", boltzDn},       // (Boltz's DN rows, the DNA unknown)
    {"protenix2", "protenix/protenix2.int8.bin.zst", r2},
    {"intellifold2", "intellifold2/intellifold2.int8.bin.zst", r2},
    {"rosettafold3", "rosettafold3/rosettafold3.int8.bin.zst", rf3Absent},   // (its absent s_inputs rows)
    {"openbind0", "openfold3/openbind0.int8.bin.zst", r2},
    {"opendde", "opendde/opendde.int8.bin.zst", r2},
    // Mol-1 (Molence Bio, Apache-2.0): int8 at the commit that published it
    {"mol1", "mol1/mol1.int8.bin.zst", "1b41e3337b861081c321420c3f4a40ff9e2a6044"},
    {"esm2", "lm/esm2.bin.zst", r2},                // (chai-1's ESM2 3B: int8 as published, its only form)
    {"esmc", "lm/esmc.bin.zst", ef2c4},             // (ESMFold2's ESM-C 6B: int8 as published, its only form)
    {"esmfold2", "esmfold2/esmfold2.bin.zst", ef2c4, "esmfold2/esmfold2.lm.npz"},
    {"esmfold2_fast", "esmfold2/esmfold2_fast.bin.zst", ef2c4, "esmfold2/esmfold2_fast.lm.npz"},
    // BioEmu2 (microsoft/bioemu2-preview, MIT; bioemu2): int8 at the commit that published it
    {"bioemu2", "bioemu2/bioemu2.int8.bin.zst", "cd1c01aa9a963a5e4e45782f456680b299c63fcb"},
  };
  return t;
}

inline const char* AF3_TERMS =
    "AlphaFold 3's parameters are Google DeepMind's, for academic, non-commercial use only, under the\n"
    "AlphaFold 3 Model Parameters Terms of Use and Prohibited Use Policy:\n"
    "  https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md\n"
    "  https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_PROHIBITED_USE_POLICY.md\n";

inline bool exists(const std::string& path) { struct stat st; return stat(path.c_str(), &st) == 0; }
inline long long fileSize(const std::string& path) { struct stat st; return stat(path.c_str(), &st) == 0 ? (long long)st.st_size : -1; }
inline void makeDirs(const std::string& dir) {
  if (system(("mkdir -p " + search::shellQuote(dir)).c_str()) != 0) throw std::runtime_error("cannot create " + dir);
}

// Where the weights live by default (a command's --weights-dir names another): ~/.cache/localfold, for every binary
// wherever it sits - a checkout, a wheel, either backend - so all of them share one copy of each model.
inline std::string home() {
  const char* user = std::getenv("HOME");
  if (!user || !*user) throw std::runtime_error("no HOME to keep the weights under: name a directory with --weights-dir");
  return std::string(user) + "/.cache/localfold";
}

struct Lock {          // one fetch of a directory at a time
  int fd;
  explicit Lock(const std::string& dir) {
    fd = open((dir + "/.fetch.lock").c_str(), O_WRONLY | O_CREAT, 0644);
    if (fd < 0 || flock(fd, LOCK_EX) != 0) throw std::runtime_error("cannot lock " + dir);
  }
  ~Lock() { if (fd >= 0) close(fd); }
};

// one URL to one file through a `.part` (a byte range of it when `range` is given)
inline void download(const std::string& url, const std::string& path, const std::string& range = "") {
  std::string part = path + ".part";
  std::string command = "curl -s -f -L" + search::CURL_AGENT + " --retry 3 --max-time 3600" + (range.empty() ? "" : " -r " + range) +
                        " -o " + search::shellQuote(part) + " " + search::shellQuote(url);
  if (system(command.c_str()) != 0) { std::remove(part.c_str()); throw std::runtime_error("could not download " + url); }
  if (rename(part.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + part);
}

// a file's size from its headers, after any redirect (the last Content-Length curl saw)
inline long long remoteSize(const std::string& url) {
  int status = 0;
  std::string headers = search::runCapture("curl -s -f -L -I" + search::CURL_AGENT + " --retry 3 " + search::shellQuote(url), status);
  if (status != 0) throw std::runtime_error("could not reach " + url);
  long long size = -1;
  size_t at = 0;
  while ((at = headers.find('\n', at)) != std::string::npos) {
    ++at;
    if (headers.size() - at > 15 && strncasecmp(headers.c_str() + at, "content-length:", 15) == 0) size = atoll(headers.c_str() + at + 15);
  }
  if (size < 0) throw std::runtime_error(url + " gave no Content-Length");
  return size;
}

// `jobs` run on up to eight threads, each said as it finishes
inline void inParallel(const std::vector<std::function<void()>>& jobs, const std::function<void(size_t done)>& said) {
  std::atomic<size_t> next{0}, done{0};
  std::mutex m;
  std::string failure;
  std::vector<std::thread> pool;
  for (int w = 0; w < 8; ++w)
    pool.emplace_back([&] {
      for (size_t k; (k = next++) < jobs.size();) {
        try { jobs[k](); } catch (const std::exception& e) { std::lock_guard<std::mutex> g(m); if (failure.empty()) failure = e.what(); continue; }
        std::lock_guard<std::mutex> g(m);
        said(++done);
      }
    });
  for (auto& t : pool) t.join();
  if (!failure.empty()) throw std::runtime_error(failure);
}

// --accept-model-terms=<model>[,...]: the models whose weight terms the command accepts without the prompt (set once,
// at startup, before any fetch). One has terms to accept: alphafold3. Any other name is refused rather than ignored.
inline std::set<std::string>& acceptedModelTerms() { static std::set<std::string> names; return names; }
inline void acceptModelTerms(const std::string& list) {
  std::set<std::string> names;
  size_t at = 0;
  while (true) {
    size_t end = list.find(',', at);
    std::string n = trimWs(list.substr(at, end == std::string::npos ? std::string::npos : end - at));
    if (n != "alphafold3") throw std::runtime_error("--accept-model-terms= takes alphafold3 (the one model whose terms are asked), not '" + n + "'");
    names.insert(n);
    if (end == std::string::npos) break;
    at = end + 1;
  }
  acceptedModelTerms() = names;
}
inline bool acceptedAf3Terms() {
  if (acceptedModelTerms().count("alphafold3")) return true;
  std::cerr << AF3_TERMS;
  if (!isatty(0)) return false;
  std::cerr << "Do you accept these terms? [y/N] " << std::flush;
  std::string answer;
  std::getline(std::cin, answer);
  answer = trimWs(answer);
  return answer == "y" || answer == "Y" || answer == "yes" || answer == "Yes";
}

inline std::string blob(const std::string& root, const std::string& name) {
  const BlobEntry* entry = nullptr;
  for (auto& b : blobTable()) if (b.name == name) entry = &b;
  if (!entry) throw std::runtime_error("af3-any-model has no blob named " + name);
  const std::string& file = entry->file;
  std::string dest = root + "/af3am-" + name, path = dest + "/" + file.substr(file.rfind('/') + 1), source = dest + "/.source";
  std::string url = AF3_ANY_MODEL + entry->commit + "/" + file;
  // 🔴 A BLOB REMEMBERS WHICH COMMIT IT CAME FROM (<dir>/.source), as a bundle does: a new revision keeps the file name,
  // so without it a re-pin would fold with the old bytes for ever. A blob with no .source predates it and is r2's.
  const std::string companion = entry->companion.empty() ? "" : dest + "/" + entry->companion.substr(entry->companion.rfind('/') + 1);
  auto current = [&] {
    return exists(path) && (companion.empty() || exists(companion)) &&
           (exists(source) ? readFile(source) == url : AF3_ANY_MODEL + AF3_ANY_MODEL_R2 + "/" + file == url);
  };
  if (current()) return dest;
  if (name == "af3" && !acceptedAf3Terms())
    throw std::runtime_error("AlphaFold 3's parameters need its terms accepted first: pass --accept-model-terms=alphafold3");
  makeDirs(dest);
  Lock lock(dest);
  if (current()) return dest;
  for (const std::string& old : {path, companion}) {
    if (old.empty() || !exists(old)) continue;
    if (old == path) { printf("  %s: af3-any-model's blob has a newer revision; fetching it afresh\n", name.c_str()); fflush(stdout); }
    // (and the old one's decompressed shards go with it: the loader reads <file>.raw/ once it has a `done`)
    std::string raw = old + ".raw";
    if (DIR* d = opendir(raw.c_str())) {
      while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n != "." && n != "..") std::remove((raw + "/" + n).c_str()); }
      closedir(d);
      rmdir(raw.c_str());
    }
    std::remove(old.c_str());
  }
  long long size = remoteSize(url);
  const int parts = 8;
  long long step = (size + parts - 1) / parts;
  std::vector<std::function<void()>> jobs;
  int count = 0;
  for (int k = 0; k < parts && k * step < size; ++k, ++count) {
    long long lo = k * step, hi = std::min(size, (k + 1) * step) - 1;
    std::string piece = path + ".part" + std::to_string(k);
    jobs.push_back([=] {
      download(url, piece, std::to_string(lo) + "-" + std::to_string(hi));
      if (fileSize(piece) != hi - lo + 1) throw std::runtime_error(url + ": range " + std::to_string(k) + " came back short");
    });
  }
  std::string base = path.substr(path.rfind('/') + 1);
  inParallel(jobs, [&](size_t done) { printf("  %s: %s (%zu/%d)\n", name.c_str(), base.c_str(), done, count); fflush(stdout); });
  {
    std::string joined = path + ".part";
    FILE* out = fopen(joined.c_str(), "wb");
    if (!out) throw std::runtime_error("cannot write " + joined);
    std::vector<char> buf(1 << 24);
    for (int k = 0; k < count; ++k) {
      std::string piece = path + ".part" + std::to_string(k);
      FILE* in = fopen(piece.c_str(), "rb");
      if (!in) throw std::runtime_error("cannot read " + piece);
      for (size_t n; (n = fread(buf.data(), 1, buf.size(), in)) > 0;) fwrite(buf.data(), 1, n, out);
      fclose(in);
      std::remove(piece.c_str());
    }
    fclose(out);
    if (fileSize(joined) != size) throw std::runtime_error(url + ": " + std::to_string(fileSize(joined)) + " bytes, not " + std::to_string(size));
    if (rename(joined.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + joined);
    if (!companion.empty()) {
      download(AF3_ANY_MODEL + entry->commit + "/" + entry->companion, companion + ".part");
      if (rename((companion + ".part").c_str(), companion.c_str()) != 0) throw std::runtime_error("cannot rename " + companion + ".part");
    }
    FILE* f = fopen(source.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + source);
    fwrite(url.data(), 1, url.size(), f); fclose(f);
  }
  printf("%s -> %s\n", name.c_str(), dest.c_str()); fflush(stdout);
  return dest;
}

// 🔴 A BUNDLE REMEMBERS WHICH REMOTE IT CAME FROM (<dir>/.source). The registry pins each bundle to a commit, and a
// re-pin that keeps the shard names (weights-NN...) would otherwise leave the old bytes in place forever - a whole
// manifest never refetched, or an interrupted download's old shards kept under a new manifest. A different remote
// empties the directory and fetches it again; a directory with no .source (fetched before it existed) is taken as is.
inline void emptyBundleDir(const std::string& dest) {
  if (DIR* d = opendir(dest.c_str())) {
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n == "." || n == ".." || n == ".fetch.lock") continue;
      std::remove((dest + "/" + n).c_str());
    }
    closedir(d);
  }
}
inline std::string bundle(const std::string& root, const std::string& key) {
  const BundleEntry* entry = nullptr;
  for (auto& b : bundleTable()) if (b.key == key) entry = &b;
  if (!entry) throw std::runtime_error("no bundle " + key + " in shared/bundles/manifests/index.js");
  std::string dest = root + "/" + entry->directory, manifest = dest + "/manifest.json", source = dest + "/.source";
  auto current = [&] { return exists(manifest) && (!exists(source) || readFile(source) == entry->remote); };
  if (current()) return dest;
  if (entry->remote.empty()) throw std::runtime_error(key + " has no published remote");
  makeDirs(dest);
  Lock lock(dest);
  if (current()) return dest;
  if (exists(source) ? readFile(source) != entry->remote : exists(manifest)) {
    printf("  %s: the registry pins another revision; fetching it afresh\n", key.c_str()); fflush(stdout);
    emptyBundleDir(dest);
  }
  { FILE* f = fopen(source.c_str(), "wb"); if (!f) throw std::runtime_error("cannot write " + source);
    fwrite(entry->remote.data(), 1, entry->remote.size(), f); fclose(f); }
  download(entry->remote + "manifest.json", manifest + ".fetching");
  Json m = parseJson(readFile(manifest + ".fetching"));
  std::set<std::string> files;
  if (const Json* tensors = m.get("tensors"))
    for (auto& [name, record] : tensors->o) if (const Json* f = record.get("file")) files.insert(f->s);
  std::vector<std::function<void()>> jobs;
  size_t present = 0;
  for (auto& f : files) {
    if (exists(dest + "/" + f)) { ++present; continue; }      // (a shard of THIS remote: the directory was emptied otherwise)
    jobs.push_back([=] { download(entry->remote + f, dest + "/" + f); });
  }
  inParallel(jobs, [&](size_t done) { printf("  %s: shard (%zu/%zu)\n", key.c_str(), present + done, files.size()); fflush(stdout); });
  if (rename((manifest + ".fetching").c_str(), manifest.c_str()) != 0) throw std::runtime_error("cannot rename " + manifest);
  printf("%s -> %s\n", key.c_str(), dest.c_str()); fflush(stdout);
  return dest;
}

// ---------------------------------------------------------------- RFD4-Proteina's int8 bundle
// The bundle LocalFold's page designs with: sokrypton/rfd4-proteina-webgpu's int8 export of nvidia/RFD4-Proteina
// (BSD 3-Clause, the Institute for Protein Design, University of Washington), at the commit LocalFold's
// model-rfd4p-int8/ was copied from - its manifest records byte offsets into these shards, so the pin is what keeps
// the two agreeing. Into root/model-rfd4p-int8/ in the layout every port reads: config.json, shards/<file>, and
// manifest.json last, with a .source as a bundle has.
inline const std::string RFD4P_INT8 =
    "https://raw.githubusercontent.com/sokrypton/rfd4-proteina-webgpu/7e93c47674eb04febff48c24e34388209f8718c3/weights/";
inline std::string rfd4p(const std::string& root) {
  std::string dest = root + "/model-rfd4p-int8", manifest = dest + "/manifest.json", source = dest + "/.source";
  auto current = [&] { return exists(manifest) && (!exists(source) || readFile(source) == RFD4P_INT8); };
  if (current()) return dest;
  makeDirs(dest + "/shards");
  Lock lock(dest);
  if (current()) return dest;
  if (exists(source) && readFile(source) != RFD4P_INT8) {
    printf("  rfd4p: another revision is pinned; fetching it afresh\n"); fflush(stdout);
    emptyBundleDir(dest + "/shards");
    std::remove(manifest.c_str());
  }
  { FILE* f = fopen(source.c_str(), "wb"); if (!f) throw std::runtime_error("cannot write " + source);
    fwrite(RFD4P_INT8.data(), 1, RFD4P_INT8.size(), f); fclose(f); }
  download(RFD4P_INT8 + "int8/manifest.json", manifest + ".fetching");
  Json m = parseJson(readFile(manifest + ".fetching"));
  std::vector<std::pair<std::string, long long>> files;
  if (const Json* shards = m.get("shards"))
    for (auto& s : shards->a)
      if (const Json* f = s.get("file")) files.push_back({f->s, s.get("bytes") ? (long long)s.get("bytes")->n : -1});
  if (files.empty()) throw std::runtime_error(RFD4P_INT8 + "int8/manifest.json names no shards");
  download(RFD4P_INT8 + "config.json", dest + "/config.json");
  std::vector<std::function<void()>> jobs;
  size_t present = 0;
  for (auto& file : files) {
    std::string f = file.first, path = dest + "/shards/" + f;      // (named, not bound: C++17 captures no binding)
    long long bytes = file.second;
    if (exists(path) && (bytes < 0 || fileSize(path) == bytes)) { ++present; continue; }
    jobs.push_back([=] {
      download(RFD4P_INT8 + "int8/" + f, path);
      if (bytes >= 0 && fileSize(path) != bytes) throw std::runtime_error(f + ": " + std::to_string(fileSize(path)) + " bytes, not " + std::to_string(bytes));
    });
  }
  inParallel(jobs, [&](size_t done) { printf("  rfd4p: shard (%zu/%zu)\n", present + done, files.size()); fflush(stdout); });
  if (rename((manifest + ".fetching").c_str(), manifest.c_str()) != 0) throw std::runtime_error("cannot rename " + manifest);
  printf("rfd4p -> %s\n", dest.c_str()); fflush(stdout);
  return dest;
}

// ---------------------------------------------------------------- the CCD, whole
// wwPDB's chemical component dictionary (every component, 51,000-odd, updated weekly), stored UNCOMPRESSED in
// <root>/ccd/components.cif: a lookup in the plain file is ~0.1 s, where inflating the 114 MB .gz is ~3 s a run. A
// binary given no --ccd reads this one when it is there (cpp/featurise/standalone.h), and the RCSB a component at
// a time when it is not.
inline const std::string CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz";
inline std::string ccdPath(const std::string& root) { return root + "/ccd/components.cif"; }
inline std::string ccd(const std::string& root) {
  std::string dir = root + "/ccd", path = ccdPath(root);
  if (exists(path)) return path;
  makeDirs(dir);
  Lock lock(dir);
  if (exists(path)) return path;
  printf("  ccd: components.cif.gz (wwPDB, ~114 MB)\n"); fflush(stdout);
  download(CCD_URL, path + ".gz");
  if (system(("gzip -dc " + search::shellQuote(path + ".gz") + " > " + search::shellQuote(path + ".part")).c_str()) != 0) {
    std::remove((path + ".part").c_str());
    throw std::runtime_error("components.cif.gz did not decompress");
  }
  std::remove((path + ".gz").c_str());
  if (rename((path + ".part").c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + path + ".part");
  printf("ccd -> %s\n", path.c_str()); fflush(stdout);
  return path;
}

// ---------------------------------------------------------------- by model: what each binary reads
// The AF3 lineage folds from af3-any-model's int8 blobs - not the registry's int5 bundles of the same names, which
// are the website's - chai-1 with ESM2 3B beside its own; AlphaFold 2's model 1 of each whole and models 2-5 as
// their deltas on it; ESMFold2 a trunk and its ESM-C tower - the released ESMFold2 and ESMFold2-Fast af3-any-model's
// float32 blobs with its ESM-C 6B, every one read as published.
struct ModelWeights { std::string port; std::vector<std::string> dirs; };
inline const std::vector<std::string>& af3Models() {
  static const std::vector<std::string> m = {"af3", "boltz2", "chai1", "protenix2", "intellifold2", "rosettafold3", "opendde", "openbind0", "mol1"};
  return m;
}
inline std::string modelNames() {
  return "af3, boltz2, chai1, protenix2, intellifold2, rosettafold3, opendde, openbind0, mol1 (af3); model_1_ptm ... model_5_ptm, "
         "model_1_multimer_v3 ... model_5_multimer_v3 (af2); ef2-fast-600m, ef2-fast-300m, ef2-fast, ef2 (ef2); bioemu2 (bioemu2); rfd4p (rfd4p)";
}
// which binary folds a model, by name alone - nothing fetched (a binary asks this before downloading anything)
inline std::string portOf(const std::string& name) {
  for (auto& m : af3Models()) if (m == name) return "af3";
  bool monomer = name.size() == 11 && name.compare(0, 6, "model_") == 0 && name.compare(7, 4, "_ptm") == 0;
  bool multimer = name.size() == 19 && name.compare(0, 6, "model_") == 0 && name.compare(7, 12, "_multimer_v3") == 0;
  if ((monomer || multimer) && name[6] >= '1' && name[6] <= '5') return "af2";
  if (name == "ef2-fast-600m" || name == "ef2-fast-300m" || name == "ef2" || name == "ef2-fast") return "ef2";
  if (name == "bioemu2") return "bioemu2";
  if (name == "rfd4p") return "rfd4p";
  throw std::runtime_error("no model " + name + ": " + modelNames());
}
inline ModelWeights model(const std::string& root, const std::string& name) {
  portOf(name);                                     // (an unknown name refused before anything is fetched)
  for (auto& m : af3Models())
    if (m == name) {
      ModelWeights w{"af3", {blob(root, name)}};
      if (name == "chai1") w.dirs.push_back(blob(root, "esm2"));
      return w;
    }
  bool monomer = name.size() == 11 && name.compare(0, 6, "model_") == 0 && name.compare(7, 4, "_ptm") == 0;
  bool multimer = name.size() == 19 && name.compare(0, 6, "model_") == 0 && name.compare(7, 12, "_multimer_v3") == 0;
  if ((monomer || multimer) && name[6] >= '1' && name[6] <= '5') {
    std::string family = monomer ? "monomer" : "multimer";
    ModelWeights w{"af2", {bundle(root, family)}};
    if (name[6] != '1') w.dirs.push_back(bundle(root, family + "-" + name[6]));
    return w;
  }
  if (name == "bioemu2") return {"bioemu2", {blob(root, "bioemu2")}};     // (af3-any-model's blob, read as it is)
  if (name == "rfd4p") return {"rfd4p", {rfd4p(root)}};
  if (name == "ef2-fast-600m") return {"ef2", {bundle(root, "ef2-fast-600m"), bundle(root, "esmc")}};
  if (name == "ef2-fast-300m") return {"ef2", {bundle(root, "ef2-fast-300m"), bundle(root, "esmc-300m")}};
  if (name == "ef2" || name == "ef2-fast")          // biohub's released ESMFold2 and ESMFold2-Fast, on ESM-C 6B
    return {"ef2", {blob(root, name == "ef2" ? "esmfold2" : "esmfold2_fast"), blob(root, "esmc")}};
  throw std::runtime_error("no model " + name + ": " + modelNames());
}

}  // namespace lf::fetch
