#pragma once

// Disable __restrict__ on Hopper/Blackwell so nvcc cannot hoist producer-dependent
// LDG loads above cudaGridDependencySynchronize() or emit read-only .CONSTANT LDG.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define ES_PDL_RESTRICT
#else
#define ES_PDL_RESTRICT __restrict__
#endif
