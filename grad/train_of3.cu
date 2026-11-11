// grad/train-of3: OpenFold3's training recipe (recipe_of3.h) on the shared core (train_core.cuh) - OpenBind-0's own,
// and AlphaFold 3's or another AF3-lineage family's parameters trained the way OpenFold3 trains.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/train-of3 grad/train_of3.cu -lcublas -lcublasLt -ldl -lcurand -lnccl
#include "train_core.cuh"
#include "recipe_of3.h"

int main(int argc, char** argv) { return trainMain<Of3Recipe>(argc, argv); }
