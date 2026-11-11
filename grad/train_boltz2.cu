// grad/train-boltz2: Boltz-2's training recipe (recipe_boltz2.h) on the shared core (train_core.cuh) - Boltz-2's own
// parameters (--source=<map>, make_boltz2_map.py) on its own losses, --stage=structure (the default) or confidence.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/train-boltz2 grad/train_boltz2.cu -lcublas -lcublasLt -ldl -lcurand -lnccl
#include "train_core.cuh"
#include "recipe_boltz2.h"

int main(int argc, char** argv) { return trainMain<Boltz2Recipe>(argc, argv); }
