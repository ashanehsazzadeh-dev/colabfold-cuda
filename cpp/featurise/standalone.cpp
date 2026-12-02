// A port as one command - see standalone.h. Compiled by g++ with the featuriser's own flags (build.sh), so the
// input a standalone fold reads is byte for byte what cpp/featurise/<port>-featurise writes.
#include <sys/file.h>
#include <fcntl.h>
#include <signal.h>
#include <chrono>
#include <fstream>
#include "standalone.h"
#include "standalone_api.h"

namespace lf::standalone {

// the featuriser's command line: the input directory first (its positional, as cpp/featurise/<port>-featurise
// takes it), then the command's flags and the port's own
static std::function<Args(const std::string&)> withAll(const std::vector<std::string>& list, const std::vector<std::string>& extra) {
  std::vector<std::string> flags = list;
  for (auto& e : extra) flags.push_back(e);
  return [flags](const std::string& dir) {
    std::vector<std::string> l = {dir};
    l.insert(l.end(), flags.begin(), flags.end());
    return Args(l);
  };
}

// what each port takes: the short form with no arguments, the whole reference with --help (<port>/README.md says the
// same at more length)
static const char* AF3_HELP = R"({cmd} - AlphaFold 3 and the eight models built on it, natively: a job in, a structure out.

usage: {cmd} (--job=<job.json> | --sequence=<SEQ>[:<SEQ>...]) [--model=<model>] [--out=<path>] [options]

  {cmd} --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
  {cmd} --sequence=MKV...:GSH... --model=boltz2 --search --samples=5 --out=complex.cif

The weights are downloaded the first time, the input featurised in this process while the GPU starts, and the
fold writes the structure and its confidences.

MODELS (--model=)
  af3            AlphaFold 3 (default) - Google DeepMind's parameters, academic non-commercial use only: the
                 first download asks you to accept the terms, or pass --accept-model-terms=alphafold3
  boltz2  chai1  protenix2  intellifold2  rosettafold3  opendde  openbind0  mol1
                 (chai1 also downloads ESM2 3B, 2.5 GB)

INPUT
  --job=<job.json>         an AlphaFold 3 job file, either dialect: proteins, DNA, RNA, ligands (CCD or SMILES),
                           ions, glycans, modified residues and bases, covalent bonds, inline alignments and
                           templates, userCCD, modelSeeds
  --sequence=<A>:<B>       the chains, joined by ':'
  --kinds=protein,dna,rna  each chain's kind, in order (protein when absent)
  --ligands=GOL,ATP        ligands by CCD code
  --smiles='CCO|c1ccccc1'  ligands by SMILES, '|'-separated (the conformer is built here)
  --modify=SEP@3[@<chain>] modified residues or bases: CODE@position (1-based), comma-separated
  --ccd=<components.cif>   read every CCD component from this local dictionary (wwPDB's components.cif, or .gz)
                           instead of fetching each from the RCSB; `fetch-weights ccd` downloads one into the weights
                           directory, which is then read by default
  --ccd-dir=<dir>          where components fetched from the RCSB are cached (default ~/.cache/localfold/ccd)

ALIGNMENT (none by default: single sequence)
  --search                 the protein chains' alignments from the ColabFold MMseqs2 server, paired for a
                           complex - SENDS YOUR SEQUENCES TO api.colabfold.com; kept as <out>.a3m
  --msa-server=<url>       the MMseqs2 server --search (and --search-templates) asks, in place of
                           https://api.colabfold.com - your own, for one
  --a3m=<a.a3m>[,<b.a3m>]  one alignment per protein chain
  --paired-a3m=<...>       a complex's paired rows
  --max-msa=1024           the rows a trunk pass reads, drawn afresh each pass (at most 1024: AlphaFold 3's num_msa)

TEMPLATES (up to four slots)
  --template=<file>:<chain>[@<query chain>]
                           a PDB or mmCIF chain aligned to a query chain (0-based); '+' joins parts into one
                           slot spanning chains (one structure placing several), '&' packs each chain's own
                           template into one slot as AlphaFold 3 does (chains masked from each other), ','
                           separates slots:
                           --template=1brs.pdb:A@0+1brs.pdb:D@1
                           --template=a.pdb:A@0&b.pdb:A@1
  --no-span-chains         a '+'-joined slot's chains masked from each other, as '&' packs them (it speaks across
                           them by default: one structure's interface)
  --search-templates       each protein chain's best four hits from the MMseqs2 search
  --template-search-chains=0,1
                           with --search: each listed chain's best hit, every chain's in one slot

FOLD
  --out=<path>             fold.pdb by default; a .cif name writes mmCIF
  --samples=N              diffusion samples per seed, ranked by AlphaFold 3's ranking score (1)
  --seed=N | --seeds=a,b   the job's modelSeeds, else 42
  --recycles=N             trunk recycles, N+1 passes (3)
  --recycle-tolerance=<A>  stop recycling once the prediction moves less than this
  --steps=N                diffusion steps (200)
  --update=euler --schedule=karras
                           AlphaFold 3's own sampler: Euler's step on its rho-7 schedule. The default is the
                           exponential step x' = r^S x + (1 - r^S) D on noise levels even in log sigma, which
                           reaches 200 Euler steps' geometry at 25; --no-churn drops the noise
                           injection
  --af3-defaults           AlphaFold 3's own run settings: 10 recycles, 5 samples
  --frames=<dir>           each intermediate result as it lands: contacts-PP-of-NN.u8 after every trunk
                           pass, frame-SSSS.pdb every diffusion step
  --save-embeddings  --save-distogram
  --motif=<file>           each diffusion step's denoised estimate has these atoms put at these coordinates - lines
                           "<token> <atom> <x> <y> <z>" (a token 0-based, or -<asym id> for a whole chain, a ligand's
                           atoms found by name), at least three; the target is fitted rigidly onto the estimate's own
                           atoms first, so the motif keeps its shape and the fold chooses where it sits
  --motif-until=<A>        ...only while the step's noise level is above A, so the last steps are the model's own

MANY FOLDS
  --batch=<file>           every line "<out> <input flags>" in this one process: the weights uploaded once, each
                           fold after the first warm, each line featurised while the ones before it fold
  --serve=<dir>            stay up with --model's weights resident, folding each job handed to <dir>
  --server=<dir>           hand this fold to the cf-af3 serving <dir> and wait for it: the featurisation and a
                           warm fold, not the weights and CUDA's start (its model is the server's)

OUTPUT (for --out=fold.pdb)
  fold.pdb                        the structure (the best sample), B-factors pLDDT
  fold_confidences.json           per-atom pLDDT, PAE, contact probabilities (AlphaFold 3's layout)
  fold_summary_confidences.json   pTM, ipTM, per-chain scores, has_clash, ranking_score
  fold_sample<k>.*, fold_ranking_scores.csv   with several samples or seeds
  fold.a3m                        the searched alignment

GPUS AND MEMORY
  --gpus=N|all             one fold across several GPUs (one process a GPU, the pair split between them) - one job
                           at a time: not with --serve, --frames, --save-* or --recycle-tolerance, nor chai1 or opendde
  --memory=<GB>            hold the fold to this much device memory (the big-input paths take over sooner)

DIAGNOSTICS
  --mem                    device memory in use at each phase, and the largest scratch buffers
  --stages                 each stage's time, the trunk's and the diffusion's
  --profile                the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's extras/CUPTI/lib64)

PRECISION
  --exact                  float32 throughout, matching the float32 reference to ~1e-6; slower. The default
                           is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32
  --no-fp8                 on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the fast path
                           without its FP8 GEMMs and attention - to match a fold made on a card without them

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)
  --accept-model-terms=alphafold3  accept DeepMind's terms without the prompt

A refusal is one line, 'Error: ...', and a nonzero exit. More: af3/README.md.
)";

static const char* AF2_HELP = R"({cmd} - AlphaFold 2, monomer and multimer, natively: a job in, a structure out.

usage: {cmd} (--job=<job.json> | --sequence=<SEQ>[:<SEQ>...]) [--model=<model>] [--out=<path>] [options]

  {cmd} --sequence=MKV... --search --out=fold.pdb
  {cmd} --sequence=<A>:<B> --model=model_1_multimer_v3 --search --out=complex.pdb

The weights are downloaded the first time, the input featurised in this process while the GPU starts, and the
fold prints a line per pass (pLDDT, pTM, ipTM, how far the structure moved) and writes the structure and its
confidences.

PROTEIN CHAINS ONLY: no ligands, nucleic acids, modified residues or covalent bonds - a job or flag carrying
one is refused, not folded without it (the af3 and ef2 binaries take them).

MODELS (--model=)
  model_1_ptm (default), model_2_ptm      the monomer, with a template embedder
  model_3_ptm, model_4_ptm, model_5_ptm   the monomer's template-free models
  model_1_multimer_v3 ... model_5_multimer_v3
  (model 1 of each is downloaded whole, 74 MB; models 2-5 as 43 MB differences on it)

INPUT
  --job=<job.json>         an AlphaFold 3 job file whose sequences are all proteins
  --sequence=<A>:<B>       the chains, joined by ':'

ALIGNMENT (none by default: single sequence)
  --search                 from the ColabFold MMseqs2 server, paired for a complex - SENDS YOUR SEQUENCES TO
                           api.colabfold.com; kept as <out>.a3m
  --msa-server=<url>       the MMseqs2 server --search asks, in place of https://api.colabfold.com
  --a3m=<a.a3m>[,<b.a3m>]  one alignment per chain
  --paired-a3m=<...>       a complex's paired rows
  --max-msa=512            cluster centres
  --max-extra=1024         extra rows
  --seed=N                 seeds which rows are sampled (0)

TEMPLATES (one slot)
  --template=<file>:<chain>[@<query chain>][+...]
                           a PDB or mmCIF chain aligned to a query chain (0-based), '+' adding parts:
                           --template=1brs.pdb:A@0+1brs.pdb:D@1  (not on monomer models 3-5)
  --template-search-chains=0,1
                           with --search: the best hit for each listed chain

FOLD
  --out=<path>             fold.pdb by default
  --recycles=N             N+1 passes (3)
  --tolerance=<A>          stop early once a pass moves the structure less than this
  --frames=<dir>           each pass as it lands: pass-PP-of-NN.pdb and .json, pae-PP-of-NN.u8,
                           contacts-PP-of-NN.u8
  --relax                  (CUDA) AlphaFold 2's amber relax on the fold: <stem>_relaxed.pdb beside it

OUTPUT (for --out=fold.pdb)
  fold.pdb                        the structure, B-factors pLDDT
  fold_confidences.json           per-atom pLDDT, PAE, and (monomer models) contact probabilities
                                  (AlphaFold 3's layout)
  fold_summary_confidences.json   pTM, ipTM, mean pLDDT
  fold.a3m                        the searched alignment

DIAGNOSTICS
  --mem                    device memory in use at each phase, and the largest scratch buffers
  --profile                the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's extras/CUPTI/lib64)

PRECISION
  --exact                  float32 throughout, matching the float32 reference to ~1e-6; slower. The default
                           is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32 except in
                           the attention and transition kernels (f16)
  --no-fp8                 on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the fast path
                           without its FP8 GEMMs and attention - to match a fold made on a card without them

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)

A refusal is one line, 'Error: ...', and a nonzero exit. More: af2/README.md.
)";

static const char* EF2_HELP = R"({cmd} - ESMFold2, natively: a sequence (or job) in, a structure out, no alignment needed.

usage: {cmd} (--job=<job.json> | --sequence=<SEQ>[:<SEQ>...]) [--model=<model>] [--out=<path>] [options]

  {cmd} --sequence=MKV... --out=fold.pdb
  {cmd} --job=fixtures/af3-jobs/calmodulin_4calcium.json --model=ef2-fast-300m --out=cam.pdb

Its language model stands in for the alignment, so nothing leaves the machine. The weights are downloaded the
first time, the input featurised in this process while the GPU starts, and the fold writes the structure and
its confidences.

MODELS (--model=)
  ef2-fast-600m        ESMFold2 on ESM-C 600M (default), 129 MB + 224 MB
  ef2-fast-300m        its 300M sibling, 129 MB + 130 MB
  ef2-fast, ef2
                       the released checkpoints on ESM-C 6B, downloaded the first time (ef2/README.md)

INPUT
  --job=<job.json>         an AlphaFold 3 job file: proteins, DNA, RNA, ligands (CCD or SMILES), ions, modified
                           residues, covalent bonds
  --sequence=<A>:<B>       the chains, joined by ':'
  --kinds=protein,dna,rna  each chain's kind, in order (protein when absent)
  --ligands=GOL,ATP        ligands by CCD code
  --smiles='CCO|c1ccccc1'  ligands by SMILES, '|'-separated
  --modify=SEP@3[@<chain>] modified residues: CODE@position (1-based), comma-separated
  --a3m=<a.a3m>[,<b.a3m>]  the released ef2-fast and ef2 only; the fast 600M/300M read no alignment
  --ccd=<components.cif>   read CCD components from this local dictionary instead of the RCSB (as af3 does)
  --ccd-dir=<dir>          where components fetched from the RCSB are cached (default ~/.cache/localfold/ccd)
  (no templates)

FOLD
  --out=<path>             fold.pdb by default
  --seed=N                 the sampler's noise (0)
  --steps=N                scheduled sampler steps: 15 (11 run), raised to 64 when the input has a ligand,
                           ion or modified residue (which fewer steps tear apart) or past 2,048 residues
  --passes=N               the trunk's passes (the checkpoint's: its recycles + 1, else 4)
  --update=exponential     the sampler's step x = r^S x + (1 - r^S) d (Blitz's) rather than Euler's;
                           --schedule=geometric spaces the levels evenly in log sigma (15 scheduled then run 13);
                           --no-churn drops the noise injection (alternatives to the default sampler)
  --frames=<dir>           intermediate results as they land: contacts-00-of-01.u8 after the trunk,
                           frame-SSSS-NNNN.pdb every sampler step
  --inputs-window=128      the atom inputs' attention window, in atoms (biohub's 128); 0 attends densely

OUTPUT (for --out=fold.pdb)
  fold.pdb                        the structure, B-factors pLDDT
  fold_confidences.json           per-atom pLDDT, PAE, contact probabilities (AlphaFold 3's layout)
  fold_summary_confidences.json   pTM, ipTM, mean pLDDT

MANY FOLDS
  --batch=<file>           every line "<out> <input flags>" in this one process: the weights uploaded once, each
                           fold after the first warm, each line featurised while the ones before it fold. A line
                           may also set its own --seed, --steps, --passes and sampler flags:
                             fold_s1.cif --job=calmodulin.json --seed=1
                             fold_s2.cif --job=calmodulin.json --seed=2

GPUS AND DIAGNOSTICS
  --gpus=N|all             the trunk across several GPUs (one process a GPU) - not with --frames
  --mem                    device memory in use at each phase, and the largest scratch buffers
  --profile                the trunk's busiest kernels, and the start-up's times (needs CUPTI)

PRECISION
  --exact                  float32 throughout, matching the float32 reference to ~1e-6; slower. The default
                           is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32
  --no-fp8                 on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the fast path
                           without its FP8 GEMMs and attention - to match a fold made on a card without them

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)

A refusal is one line, 'Error: ...', and a nonzero exit. More: ef2/README.md.
)";

static const char* BIOEMU2_HELP = R"({cmd} - BioEmu2, natively: a sequence (or job) in, a structure or an ensemble out.

usage: {cmd} (--job=<job.json> | --sequence=<SEQ>[:<SEQ>...]) [--out=<path>] [options]

  {cmd} --sequence=MKV... --out=fold.pdb
  {cmd} --job=fixtures/bioemu2/6mrr.json --mode=equilibrium --samples=10 --out=ens.pdb
  {cmd} --job=fixtures/bioemu2/6mrr.json --propagate-from=ens.pdb --lag-ns=1 --propagation-steps=5 --samples=2 --out=traj.pdb

microsoft/bioemu2-preview (MIT). The weights are downloaded the first time, the input featurised in this process
while the GPU starts, and every sample written. It has NO confidence head: the structures carry no pLDDT, and the
confidences file holds the distogram's contact probabilities alone.

INPUT
  --job=<job.json>         an AlphaFold 3 job file: proteins, DNA, RNA, ligands (CCD or SMILES), ions, modified
                           residues, covalent bonds
  --sequence=<A>:<B>       protein chains, joined by ':'
  --a3m=<a.a3m>[,<b.a3m>]  an alignment: one merged over the protein chains, or one a protein chain
  --paired-a3m=<...>       ...and the paired rows of a complex, the same way
  --ccd=<components.cif>   read CCD components from this local dictionary instead of the RCSB
  --ccd-dir=<dir>          where components fetched from the RCSB are cached (default ~/.cache/localfold/ccd)
  (no templates and no search: bring an alignment with --a3m or in the job)

MODE
  --mode=structure         one most-likely structure a sample (default)
  --mode=equilibrium       samples of the equilibrium ensemble
  --contacts=<file.json>   contact restraints (BioEmu2's Contact list; see bioemu2/README.md)
  --propagate-from=<pdb|cif> [--lag-ns=<ns>] [--propagation-steps=<k>]
                           a trajectory from a structure of this same input, k steps of the lag each
                           (lag 1 ns and 1 step by default)

FOLD
  --out=<path>             fold.pdb by default; sample k > 0 to <stem>_sample-<k>.pdb
  --samples=N              samples (5); a propagation runs N trajectories
  --steps=N                sampler steps (200)
  --seed=N                 the sampler's noise (0)
  --passes=N               trunk passes (4)
  --sampler=edm            BioEmu2's plain EDM sampler (default); edm_gd steers each denoised estimate with its
                           physicality potentials (bond lengths and angles, clashes, chirality, planarity), edm_fk
                           adds Feynman-Kac resampling across the samples. Steered, the samples are its particles;
                           the bond-geometry tables are fetched from BioEmu2's repository the first time. edm_fkc
                           is the Feynman-Kac corrector, the potentials' gradient taken back through the denoiser
                           (slower: a reverse pass a particle a step). Not with a propagation.
  --potentials=<file.yaml> the steered samplers' potentials, in BioEmu2's own --potentials format (its defaults
                           when absent)

OUTPUT (for --out=fold.pdb)
  fold.pdb, fold_sample-<k>.pdb   the samples
  fold_confidences.json           the contact probabilities (AlphaFold 3's layout); pLDDT and PAE null
  fold_summary_confidences.json   the summary's fields, null: BioEmu2 has no confidence head

DIAGNOSTICS
  --mem                    device memory in use at each phase, and the largest scratch buffers

PRECISION
  --exact                  float32 throughout, matching the float32 reference to ~1e-6; slower. The default
                           is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32
  --no-fp8                 on a card with FP8 tensor instructions (CUDA, compute capability 8.9 on), the fast path
                           without its FP8 GEMMs and attention - to match a fold made on a card without them

WEIGHTS
  --weights-dir=<dir>             where the weights are kept, and downloaded to when absent (default below)

A refusal is one line, 'Error: ...', and a nonzero exit. More: bioemu2/README.md.
)";

// the help, its own command named as it was run (./cf-af3 from a checkout, cf-af3 on the PATH from LocalFold's wheel)
static std::string helpFor(const std::string& port, const std::string& cmd) {
  std::string h = port == "af3" ? AF3_HELP : port == "af2" ? AF2_HELP : port == "bioemu2" ? BIOEMU2_HELP : EF2_HELP;
  for (size_t at = h.find("{cmd}"); at != std::string::npos; at = h.find("{cmd}", at + cmd.size())) h.replace(at, 5, cmd);
  return h;
}

static void usage(const std::string& port, const std::string& cmd, bool full) {
  std::string h = helpFor(port, cmd);
  if (full) {
    fputs(h.c_str(), stdout);
    printf("\nWithout --weights-dir the weights live under %s.\n", fetch::home().c_str());
    return;
  }
  // the short form: the help's first lines, up to the examples
  size_t cut = h.find("\n\n", h.find("usage:"));
  cut = h.find("\n\n", cut + 2);
  fprintf(stderr, "%s\n\nrun %s --help for every option\n", h.substr(0, cut).c_str(), cmd.c_str());
}

// the model's weights, by its --model name (fetch.h's one table), refused when it is another port's
// the CCD a run reads: the one it names (--ccd), else the dictionary `fetch-weights ccd` put beside the weights,
// else none (the RCSB, a component at a time)
static std::vector<std::string> ccdFlag(const Run& run) {
  if (!run.args.option("ccd").empty() || !fetch::exists(fetch::ccdPath(run.home))) return {};
  return {"--ccd=" + fetch::ccdPath(run.home)};
}

// the model's weights, by its --model name (fetch.h's one table) - its port checked by name FIRST, so a model asked
// of the wrong binary is refused before AlphaFold 3's terms prompt or a download
static fetch::ModelWeights weightsFor(const Run& run, const std::string& port) {
  std::string owner = fetch::portOf(run.model);
  if (owner != port) throw std::runtime_error(run.model + " is folded by the " + owner + " binary, not the " + port + " one");
  // (several GPUs, a process each: one fetches while the others wait on the lock, then find the weights there)
  int lock = mgRank() >= 0 ? open((run.home + "/.localfold-fetch.lock").c_str(), O_CREAT | O_RDWR, 0644) : -1;
  if (lock >= 0) flock(lock, LOCK_EX);
  fetch::ModelWeights w = fetch::model(run.home, run.model);
  if (lock >= 0) { flock(lock, LOCK_UN); close(lock); }
  return w;
}

// ---- AlphaFold 3: a fold, a batch of them in one process, or a resident server and the folds handed to it

// a --batch line as a shell splits it: words, with '...' and "..." each one word
static std::vector<std::string> shellWords(const std::string& line) {
  std::vector<std::string> words;
  std::string w;
  bool any = false;
  for (size_t i = 0; i < line.size(); ++i) {
    char c = line[i];
    if (c == '\'' || c == '"') {
      size_t end = line.find(c, i + 1);
      if (end == std::string::npos) throw std::runtime_error("an unclosed quote in: " + line);
      w += line.substr(i + 1, end - i - 1); i = end; any = true;
    } else if (c == ' ' || c == '\t') {
      if (any) { words.push_back(w); w.clear(); any = false; }
    } else { w += c; any = true; }
  }
  if (any) words.push_back(w);
  return words;
}

// a path as an absolute one: a resident server runs in another directory than the command that hands it a job
static std::string absolute(const std::string& path) {
  if (path.empty() || path[0] == '/') return path;
  char cwd[4096];
  if (!getcwd(cwd, sizeof cwd)) throw std::runtime_error("no working directory");
  return std::string(cwd) + "/" + path;
}

static int runFold(int (*fold)(int, char**), std::vector<std::string> a) {
  std::vector<char*> argv;
  for (auto& x : a) argv.push_back(x.data());
  argv.push_back(nullptr);
  return fold((int)a.size(), argv.data());
}

// what a run's flags are without the named ones
static std::vector<std::string> without(const std::vector<std::string>& flags, const std::set<std::string>& names) {
  std::vector<std::string> out;
  for (auto& f : flags) if (!names.count(flagName(f))) out.push_back(f);
  return out;
}

// --server=<dir>: featurise here for the model a resident cf-af3 holds (--serve=<dir>), hand it the job, wait for it,
// and say what it said - each fold then pays the featurisation and a warm fold, not the weights and CUDA's start
static int af3Client(Run& run) {
  const std::string dir = run.args.option("server");
  if (!fetch::exists(dir + "/model") || !fetch::exists(dir + "/pid"))
    throw std::runtime_error("nothing serves at " + dir + " - start one with: cf-af3 --serve=" + dir + " [--model=<model>]");
  std::string model = readFile(dir + "/model"); while (!model.empty() && isspace((unsigned char)model.back())) model.pop_back();
  const int pid = atoi(readFile(dir + "/pid").c_str());
  auto alive = [pid] { return pid > 0 && kill(pid, 0) == 0; };
  if (!alive()) throw std::runtime_error("the cf-af3 that served " + dir + " has stopped - start one with --serve=" + dir);
  if (!run.args.option("model").empty() && run.model != model)
    throw std::runtime_error(dir + " serves " + model + ", not " + run.model + " (one model a server)");
  // the input, featurised for the server's model, in a directory the server can read
  std::string in = tempDir();
  std::vector<std::string> extra = {"--no-weights", "--family=" + model};
  Run probe = run; probe.model = model;
  for (auto& f : ccdFlag(probe)) extra.push_back(f);
  featuriseAf3Into(withAll(without(run.list, {"server"}), extra)(in), in);
  // the job: its input, then a flag a line (--out, --frames and --motif absolute: the server runs elsewhere)
  std::string flags = in + "\n";
  bool out = false;
  for (auto& f : run.foldFlags()) {
    std::string n = flagName(f);
    if (n == "server") continue;
    if (n == "out" || n == "frames" || n == "motif") { flags += "--" + n + "=" + absolute(run.args.option(n)) + "\n"; out |= n == "out"; continue; }
    flags += f + "\n";
  }
  if (!out) flags += "--out=" + absolute(run.out) + "\n";
  std::string id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(getpid());
  std::string base = dir + "/" + id;
  writeText(base + ".tmp", flags);
  if (rename((base + ".tmp").c_str(), (base + ".job").c_str()) != 0) throw std::runtime_error("cannot hand " + dir + " a job");
  while (!fetch::exists(base + ".done")) {
    if (!alive()) {
      if (fetch::exists(base + ".log")) fputs(readFile(base + ".log").c_str(), stdout);
      throw std::runtime_error("the cf-af3 serving " + dir + " stopped during this fold (its own output: " + dir + "/server.log, if it was started with one)");
    }
    usleep(2000);
  }
  if (fetch::exists(base + ".log")) fputs(readFile(base + ".log").c_str(), stdout);
  fflush(stdout);
  const int code = atoi(readFile(base + ".done").c_str());
  unlink((base + ".log").c_str()); unlink((base + ".done").c_str());
  std::string parent = in.substr(0, in.rfind('/'));
  if (system(("rm -rf " + search::shellQuote(parent)).c_str())) {}
  return code;
}

// --batch=<file>: every line "<out> <input flags>" in ONE process - the weights uploaded once, every fold after the
// first warm - each line featurised on a thread while the ones before it fold (the fold waits for each in turn, and
// stops at one whose featurisation failed)
static std::vector<std::string> BATCH_DIRS;
static int af3Batch(Run& run, const std::vector<std::string>& foldArgs, const std::vector<std::string>& extra,
                    int (*fold)(int, char**), const char* argv0) {
  std::ifstream file(run.args.option("batch"));
  if (!file) throw std::runtime_error("cannot read " + run.args.option("batch"));
  std::vector<std::vector<std::string>> lines;
  std::vector<std::string> outs;
  for (std::string line; std::getline(file, line);) {
    std::vector<std::string> w = shellWords(line);
    if (w.empty() || w[0][0] == '#') continue;
    outs.push_back(w[0]);
    w.erase(w.begin());
    // (the command's own input flags apply to every line, after the line's own)
    for (auto& f : run.list) if (inputFlags().count(flagName(f))) w.push_back(f);
    lines.push_back(w);
  }
  if (lines.empty()) throw std::runtime_error("no folds in " + run.args.option("batch"));
  for (size_t k = 0; k < lines.size(); ++k) BATCH_DIRS.push_back(tempDir());
  std::atexit([] {
    for (int k = 0; !FEATURISED && k < 20000; ++k) usleep(1000);
    if (!FEATURISED) return;
    for (auto& d : BATCH_DIRS) if (system(("rm -rf " + search::shellQuote(d.substr(0, d.rfind('/')))).c_str())) {}
  });
  std::thread([lines, extra] {
    for (size_t k = 0; k < lines.size(); ++k) {
      try {
        featuriseAf3Into(withAll(lines[k], extra)(BATCH_DIRS[k]), BATCH_DIRS[k]);
      } catch (const std::exception& e) {
        fprintf(stderr, "Error (line %zu): %s\n", k + 1, e.what()); fflush(stderr);
        try { fetch::makeDirs(BATCH_DIRS[k]); writeText(BATCH_DIRS[k] + "/model.failed", std::string(e.what()) + "\n"); } catch (...) {}
        break;                      // (the fold stops at this one; the folds before it stand)
      }
    }
    FEATURISED = true;
  }).detach();
  std::string ins, os;
  for (size_t k = 0; k < lines.size(); ++k) { ins += (k ? "," : "") + BATCH_DIRS[k]; os += (k ? "," : "") + outs[k]; }
  std::vector<std::string> a = {argv0, ins};
  for (auto& f : foldArgs) a.push_back(f);
  a.push_back("--out=" + os);
  a.push_back("--wait-input=0");
  return runFold(fold, a);
}

// The fold's precision: --fast unless the command names --exact (the float32 oracle path), which reaches the fold
// through foldFlags() itself. Both repositories' ports take --fast; colabfold-cuda's take it as their default as well.
inline std::vector<std::string> precisionFlag(const Run& run) {
  for (auto& a : run.list) if (a == "--exact") return {};
  return {"--fast"};
}

static int af3(Run& run, int (*fold)(int, char**), const char* argv0) {
  // (option(), not has(): has() matches a bare --flag, and each of these takes a value)
  if (!run.args.option("server").empty()) return af3Client(run);
  const bool serve = !run.args.option("serve").empty(), batch = !run.args.option("batch").empty();
  if (serve && batch) throw std::runtime_error("--serve and --batch are two ways to fold many jobs: one at a time");
  if (serve)
    for (auto& f : run.list)
      if (inputFlags().count(flagName(f)))
        throw std::runtime_error("--serve takes no input (--" + flagName(f) + "): hand it jobs with cf-af3 --server=<dir> --job=...");
  fetch::ModelWeights w = weightsFor(run, "af3");
  std::vector<std::string> foldArgs = {"--bundle=" + w.dirs[0], "--family=" + run.model};
  if (w.dirs.size() > 1) foldArgs.push_back("--esm-bundle=" + w.dirs[1]);       // (chai-1's ESM2 3B)
  foldArgs.push_back("--fold");
  for (auto& f : precisionFlag(run)) foldArgs.push_back(f);
  for (auto& f : without(run.foldFlags(), {"batch", "out"})) foldArgs.push_back(f);
  std::vector<std::string> extra = {"--no-weights", "--family=" + run.model};
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  // --serve=<dir>: stay up with this model's weights resident, folding each job handed to <dir> (by --server=<dir>):
  // which model, and which process, are written there for those commands to check
  if (serve) {
    const std::string dir = run.args.option("serve");
    fetch::makeDirs(dir);
    writeText(dir + "/model", run.model + "\n");
    writeText(dir + "/pid", std::to_string(getpid()) + "\n");
    std::vector<std::string> a = {argv0, "-"};
    for (auto& f : foldArgs) a.push_back(f);
    return runFold(fold, a);
  }
  if (batch) return af3Batch(run, foldArgs, extra, fold, argv0);
  foldArgs.push_back("--out=" + run.out);
  auto args = withAll(run.list, extra);
  return featuriseAndFold(run, [args](const std::string& dir) { featuriseAf3Into(args(dir), dir); }, foldArgs, fold, argv0);
}

static int af2(Run& run, int (*fold)(int, char**), const char* argv0) {
  fetch::ModelWeights w = weightsFor(run, "af2");
  std::string bundle = w.dirs[0];
  std::vector<std::string> foldArgs = {"--bundle=" + bundle};
  for (auto& f : precisionFlag(run)) foldArgs.push_back(f);
  // models 2-5 of each are published as deltas on model 1, read as the page reads them
  if (w.dirs.size() > 1) foldArgs.push_back("--delta=" + w.dirs[1]);
  std::string warm = af2WarmShape(run.args);
  if (!warm.empty()) foldArgs.push_back("--warm=" + warm);
  for (auto& f : run.foldFlags({"recycles"})) if (flagName(f) != "seed") foldArgs.push_back(f);   // (--seed: the alignment's)
  auto args = withAll(run.list, {"--bundle=" + bundle});
  return featuriseAndFold(run, [args](const std::string& dir) { featuriseAf2Into(args(dir), dir); }, foldArgs, fold, argv0);
}

// 🔴 THE PAGE'S FLOOR FOR PER-ATOM TOKENS: a ligand or a modified residue is torn at the checkpoint's 15 scheduled
// steps (11 run) and whole at 64 (web/esmfold2-model.js ESMFOLD2_ATOMISED_STEPS; python/localfold/worker.py applies it too)
// - and for a long input, past 2,048 residues, whose backbone 11 steps leave short (ESMFOLD2_LONG_RESIDUES)
static bool ef2WantsMoreSteps(const Args& args) {
  bool atomised = !args.option("ligands").empty() || !args.option("smiles").empty() || !args.option("modify").empty();
  size_t residues = 0;
  for (auto& c : splitNonEmpty(args.option("sequence"), ':')) residues += c.size();
  if (!args.option("job").empty()) {
    Expanded request = expandEntities(jobFromJson(readFile(args.option("job"))).entities);
    atomised = atomised || !request.ligands.empty() || !request.modifications.empty();
    for (auto& c : request.chains) residues += c.size();
  }
  return atomised || residues > 2048;
}

// --batch=<file> for ESMFold2: every line "<out> <input flags> [--seed= --steps= --passes= and the sampler's]" in ONE
// process - the weights uploaded once, every fold after the first warm, each line featurised on a thread while the
// ones before it fold. The fold is the port's own resident server (--serve, which both backends' ESMFold2 has): each
// featurised line is handed to it as a job, its output printed as it finishes, and a last job stops it. A line whose
// featurisation fails is reported and skipped; the batch then exits 1 when every other line has folded.
static const std::set<std::string> EF2_JOB_FLAGS = {"seed", "steps", "passes", "update", "schedule", "no-churn"};
static std::atomic<int> EF2_BATCH_FAILED{0};
static std::atomic<bool> EF2_BATCH_REPORTED{false};
static int ef2Batch(Run& run, const std::vector<std::string>& serverArgs, const std::vector<std::string>& extra,
                    int (*fold)(int, char**), const char* argv0) {
  std::ifstream file(run.args.option("batch"));
  if (!file) throw std::runtime_error("cannot read " + run.args.option("batch"));
  struct Line { std::string out; std::vector<std::string> input, job; };
  std::vector<Line> lines;
  // (the command's own: its input flags apply to every line, after the line's own; its --seed, --steps... to every
  // job, before the line's own - which then win)
  std::vector<std::string> commandInput, commandJob;
  for (auto& f : run.list) {
    if (inputFlags().count(flagName(f))) commandInput.push_back(f);
    else if (EF2_JOB_FLAGS.count(flagName(f))) commandJob.push_back(f);
  }
  int number = 0;
  for (std::string text; std::getline(file, text);) {
    ++number;
    std::vector<std::string> w = shellWords(text);
    if (w.empty() || w[0][0] == '#') continue;
    Line l; l.out = absolute(w[0]); l.job = commandJob;
    for (size_t i = 1; i < w.size(); ++i) {
      const std::string n = flagName(w[i]);
      if (inputFlags().count(n)) l.input.push_back(w[i]);
      else if (EF2_JOB_FLAGS.count(n)) l.job.push_back(w[i]);
      else throw std::runtime_error("--batch line " + std::to_string(number) + ": " + w[i] + " is not a flag a line takes "
                                    "(its input's, and --seed, --steps, --passes, --update, --schedule, --no-churn)");
    }
    for (auto& f : commandInput) l.input.push_back(f);
    lines.push_back(l);
  }
  if (lines.empty()) throw std::runtime_error("no folds in " + run.args.option("batch"));
  const std::string serve = tempDir();
  fetch::makeDirs(serve);
  for (size_t k = 0; k < lines.size(); ++k) BATCH_DIRS.push_back(tempDir());
  BATCH_DIRS.push_back(serve);
  // (the server sends each job's output to the job's log, through file descriptor 1: the logs are printed through a
  // copy of it taken now)
  FILE* console = fdopen(dup(1), "w");
  // (the server ends at the last job, every line reported by then; ending sooner it failed - starting up, say - and the
  // featuriser's thread may still be writing, so its directories stay, as a single fold's do)
  std::atexit([] {
    if (!EF2_BATCH_REPORTED) {
      fprintf(stderr, "Error: the fold stopped before every line of the batch was folded\n");
      fflush(stdout); fflush(stderr); _exit(1);
    }
    for (auto& d : BATCH_DIRS) if (system(("rm -rf " + search::shellQuote(d.substr(0, d.rfind('/')))).c_str())) {}
    if (EF2_BATCH_FAILED) { fflush(stdout); fflush(stderr); _exit(1); }
  });
  std::thread([lines, extra, serve, console] {
    std::vector<std::string> handed;               // (each job's id, in order)
    std::thread reporter;
    std::atomic<bool> allHanded{false};
    auto jobPath = [&serve](size_t k) { char id[16]; snprintf(id, sizeof id, "%06zu", k); return serve + "/" + id; };
    reporter = std::thread([&] {
      for (size_t k = 0; k < lines.size(); ++k) {
        const std::string base = jobPath(k);
        // (a line never handed - its featurisation failed - has no job: the next one is waited for instead)
        while (!fetch::exists(base + ".done")) {
          if (fetch::exists(base + ".skipped")) break;
          usleep(2000);
        }
        if (fetch::exists(base + ".skipped")) { unlink((base + ".skipped").c_str()); continue; }
        if (fetch::exists(base + ".log")) fputs(readFile(base + ".log").c_str(), console);
        const int code = atoi(readFile(base + ".done").c_str());
        if (code != 0) { fprintf(console, "Error (line %zu, %s): the fold exited %d\n", k + 1, lines[k].out.c_str(), code); ++EF2_BATCH_FAILED; }
        fflush(console);
        unlink((base + ".log").c_str()); unlink((base + ".done").c_str());
      }
    });
    for (size_t k = 0; k < lines.size(); ++k) {
      const std::string dir = BATCH_DIRS[k], base = jobPath(k);
      std::vector<std::string> job = lines[k].job;
      try {
        Args a = withAll(lines[k].input, extra)(dir);
        bool steps = false;
        for (auto& f : job) steps |= flagName(f) == "steps";
        if (!steps && ef2WantsMoreSteps(a)) job.insert(job.begin(), "--steps=64");
        featuriseEsmfold2Into(a, dir);
      } catch (const std::exception& e) {
        fprintf(console, "Error (line %zu, %s): %s\n", k + 1, lines[k].out.c_str(), e.what()); fflush(console);
        ++EF2_BATCH_FAILED;
        writeText(base + ".skipped", "");
        continue;
      }
      std::string text = dir + "\n--out=" + lines[k].out + "\n";
      for (auto& f : job) text += f + "\n";
      writeText(base + ".tmp", text);
      rename((base + ".tmp").c_str(), (base + ".job").c_str());
    }
    reporter.join();
    FEATURISED = true;
    EF2_BATCH_REPORTED = true;
    writeText(serve + "/zzzzzz.tmp", "quit\n");     // (after every job's: the server takes jobs in name order)
    rename((serve + "/zzzzzz.tmp").c_str(), (serve + "/zzzzzz.job").c_str());
  }).detach();
  std::vector<std::string> a = {argv0, "-"};
  for (auto& f : serverArgs) a.push_back(f);
  a.push_back("--serve=" + serve);
  return runFold(fold, a);
}

static int ef2(Run& run, int (*fold)(int, char**), const char* argv0) {
  if (!run.args.option("a3m").empty() && (run.model == "ef2-fast-600m" || run.model == "ef2-fast-300m"))    // (before fetching)
    throw std::runtime_error(run.model + " folds from the sequence alone (it reads no alignment): --a3m is for the released ef2-fast and ef2");
  fetch::ModelWeights w = weightsFor(run, "ef2");
  std::string trunk = w.dirs[0], tower = w.dirs[1];
  // (the experimental tier zeroes the alignment's features and has no MSA encoder: an alignment there is read by
  // nothing, so it was refused above rather than dropped; the released ef2-fast reads its profile, ef2 also encodes it)
  std::vector<std::string> foldArgs = {"--fold-bundle=" + trunk, "--esmc-bundle=" + tower};
  for (auto& f : precisionFlag(run)) foldArgs.push_back(f);
  if (!run.args.option("batch").empty()) {          // (--batch: the server's flags only - a line's own go to its job)
    if (!run.args.option("out").empty()) throw std::runtime_error("--batch names each fold's output on its line: no --out");
    for (auto& f : run.foldFlags()) if (flagName(f) != "batch" && !EF2_JOB_FLAGS.count(flagName(f))) foldArgs.push_back(f);
    std::vector<std::string> extra = {"--fold-bundle=" + trunk};
    for (auto& f : ccdFlag(run)) extra.push_back(f);
    return ef2Batch(run, foldArgs, extra, fold, argv0);
  }
  std::string warm = ef2WarmShape(run.args);
  if (!warm.empty()) foldArgs.push_back("--warm=" + warm);
  for (auto& f : run.foldFlags()) foldArgs.push_back(f);
  if (run.args.option("steps").empty() && ef2WantsMoreSteps(run.args)) foldArgs.push_back("--steps=64");
  std::vector<std::string> extra = {"--fold-bundle=" + trunk};
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  auto args = withAll(run.list, extra);
  return featuriseAndFold(run, [args](const std::string& dir) { featuriseEsmfold2Into(args(dir), dir); }, foldArgs, fold, argv0);
}

// BioEmu2: its featuriser's flags (bioemu2_export.h) stay out of the fold's command line, which refuses what it does
// not know
static const std::set<std::string> BIOEMU2_INPUT = {"mode", "contacts", "propagate-from", "lag-ns", "propagation-steps"};

static int bioemu2(Run& run, int (*fold)(int, char**), const char* argv0) {
  fetch::ModelWeights w = weightsFor(run, "bioemu2");
  std::vector<std::string> foldArgs = {"--weights=" + w.dirs[0]};
  for (auto& f : precisionFlag(run)) foldArgs.push_back(f);
  for (auto& f : run.foldFlags()) if (!BIOEMU2_INPUT.count(flagName(f))) foldArgs.push_back(f);
  std::vector<std::string> extra;
  for (auto& f : ccdFlag(run)) extra.push_back(f);
  // (a steered sampler reads the steering tables, which the featuriser writes only when asked)
  const std::string sampler = run.args.option("sampler", "edm");
  if (sampler == "edm_gd" || sampler == "edm_fk" || sampler == "edm_fkc") extra.push_back("--steering");
  auto args = withAll(run.list, extra);
  return featuriseAndFold(run, [args](const std::string& dir) { featuriseBioemu2Into(args(dir), dir); }, foldArgs, fold, argv0);
}

// the input flags each port's featuriser reads (cpp/featurise/<port>_export.h): any other input flag is refused by
// name rather than dropped - a template handed to ESMFold2 must not fold as though it were not there
static const std::set<std::string>& readsInput(const std::string& port) {
  static const std::set<std::string> AF3 = {"job", "sequence", "a3m", "paired-a3m", "search", "search-templates", "template",
                                            "template-search-chains", "kinds", "ligands", "smiles", "modify", "max-msa", "no-span-chains", "ccd"};
  static const std::set<std::string> AF2 = {"job", "sequence", "a3m", "paired-a3m", "search", "template", "template-search-chains",
                                            "max-msa", "max-extra", "msa-mask", "template-pad"};
  static const std::set<std::string> EF2 = {"job", "sequence", "a3m", "kinds", "ligands", "smiles", "modify", "ccd", "max-msa"};
  static const std::set<std::string> BIOEMU2 = {"job", "sequence", "a3m", "paired-a3m", "ccd", "max-msa"};
  return port == "af3" ? AF3 : port == "af2" ? AF2 : port == "bioemu2" ? BIOEMU2 : EF2;
}

int main(const char* port, int argc, char** argv, int (*fold)(int, char**)) {
  std::string name = port;
  try {
    const std::string cmd = argc > 0 && argv[0] && *argv[0] ? argv[0] : name;
    if (argc < 2) { usage(name, cmd, false); return 1; }
    for (int i = 1; i < argc; ++i)
      if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(name, cmd, true); return 0; }
    Run run(argc, argv, name == "af3" ? "af3" : name == "af2" ? "model_1_ptm" : name == "bioemu2" ? "bioemu2" : "ef2-fast-600m");
    for (auto& a : run.list) {
      std::string n = flagName(a);
      if (inputFlags().count(n) && !readsInput(name).count(n)) throw std::runtime_error(name + " takes no --" + n);
    }
    if (name == "af3") return af3(run, fold, argv[0]);
    if (name == "af2") return af2(run, fold, argv[0]);
    if (name == "bioemu2") return bioemu2(run, fold, argv[0]);
    return ef2(run, fold, argv[0]);
  } catch (const std::exception& e) {
    fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}

}  // namespace lf::standalone
