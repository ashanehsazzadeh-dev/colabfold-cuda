// grad/train-protenix: Protenix's training recipe (recipe_protenix.h) on the shared core (train_core.cuh) - protenix2's
// parameters (Protenix-v2) trained as bytedance/Protenix trains them.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/train-protenix grad/train_protenix.cu -lcublas -lcublasLt -ldl -lcurand -lnccl
#include "train_core.cuh"
#include "recipe_protenix.h"

int main(int argc, char** argv) { return trainMain<ProtenixRecipe>(argc, argv); }
