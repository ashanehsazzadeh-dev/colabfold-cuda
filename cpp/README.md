# colabfold-cpp

The host C++ shared by the native ports, colabfold-cuda (NVIDIA) and colabfold-metal (Apple). Both carry this repository
as a git subtree at `cpp/`, so there is one copy of it.

- `featurise/` - the featurisers: a job JSON in, each port's input out, for AlphaFold 3 and the models built on it
  (Boltz-2, Chai-1, IntelliFold-2, Mol-1, OpenBind-0, OpenDDE, Protenix-2, RoseTTAFold3), AlphaFold 2, ESMFold2 and
  BioEmu2, plus the weight fetcher and the MMseqs2 search client. Each featuriser is held to its model's own genuine
  featuriser, and byte for byte to LocalFold's JavaScript twin (shared/ in sokrypton/localfold).
- `featurise/chem.h`, `canon_rank.h` - SMILES parsing, distance-geometry conformers and RDKit's canonical atom ranking,
  written without RDKit and gated against it.
- `rfd4p/` - RFdiffusion-style design inputs; `af3/`, `bioemu2/` - host sources shared by the ports' builds.

Build it through a port: `bash build.sh featurise` in colabfold-cuda or colabfold-metal (g++ -std=c++17 -O2
-ffp-contract=off, no other dependency).

## Working on it from a port

Edit `cpp/` in either port as usual, then send the change here and bring it into the other port:

    git subtree push --prefix=cpp https://github.com/sokrypton/colabfold-cpp.git main   # from the port you edited
    git subtree pull --prefix=cpp https://github.com/sokrypton/colabfold-cpp.git main --squash   # in the other

Each port's `dev/check_cpp.sh` fails when its `cpp/` differs from this repository's main.
