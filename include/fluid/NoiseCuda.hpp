#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

// Each launcher uses the default stream, matching the fluid solver's ordering.
void launchSimplexNoise(float* output, std::size_t width, std::size_t height,
                        float sample_time, float frequency, int seed, cudaStream_t stream = 0);

void launchTensorBasisNoise(__half* basis_x, __half* basis_y, float* padded_output,
                            float* output, std::size_t width, std::size_t height,
                            std::size_t padded_width, std::size_t padded_height,
                            float sample_time, int seed, cudaStream_t stream = 0);
