// grad/train-rf3: RoseTTAFold3's training recipe (recipe_rf3.h) on the shared core (train_core.cuh) - rosettafold3's
// parameters trained as RosettaCommons' foundry trains them.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/train-rf3 grad/train_rf3.cu -lcublas -lcublasLt -ldl -lcurand -lnccl
#include "train_core.cuh"
#include "recipe_rf3.h"

int main(int argc, char** argv) { return trainMain<Rf3Recipe>(argc, argv); }
