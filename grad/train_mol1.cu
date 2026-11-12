// grad/train-mol1: Mol-1's training recipe (recipe_mol1.h - Protenix's, Mol-1 being its fork) on the shared core
// (train_core.cuh) - mol1's parameters, its PairMixer trunk composed by the core.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/train-mol1 grad/train_mol1.cu -lcublas -lcublasLt -ldl -lcurand -lnccl
#include "train_core.cuh"
#include "recipe_mol1.h"

int main(int argc, char** argv) { return trainMain<Mol1Recipe>(argc, argv); }
