#include "fluid/NoiseCuda.hpp"
#include "fluid/FastNoiseLite.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

int main() {
    constexpr std::size_t width = 50, height = 37;
    constexpr std::size_t padded_width = 64, padded_height = 48;
    constexpr int seed = 42;
    const std::size_t bytes = width * height * sizeof(float);
    float *field = nullptr, *padded = nullptr;
    __half *rows = nullptr, *columns = nullptr;
    check(cudaMalloc(&field, bytes));
    check(cudaMalloc(&rows, padded_height * 16 * sizeof(__half)));
    check(cudaMalloc(&columns, padded_width * 16 * sizeof(__half)));
    check(cudaMalloc(&padded, padded_width * padded_height * sizeof(float)));

    FastNoiseLite cpu(seed);
    cpu.SetNoiseType(FastNoiseLite::NoiseType_OpenSimplex2);
    cpu.SetFrequency(0.025f);
    std::vector<float> values(width * height), previous(width * height);
    float max_error = 0.0f;
    for (float time : {0.2f, 20.0f, 40.0f}) {
        launchSimplexNoise(field, width, height, time, 0.025f, seed);
        check(cudaGetLastError());
        check(cudaMemcpy(values.data(), field, bytes, cudaMemcpyDeviceToHost));
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const float expected = cpu.GetNoise(static_cast<float>(x),
                                                     static_cast<float>(y), time);
                const float observed = values[y * width + x];
                if (!std::isfinite(observed)) throw std::runtime_error("Nonfinite simplex noise");
                max_error = std::max(max_error, std::abs(expected - observed));
            }
        }
    }
    std::cout << "GPU OpenSimplex2 max absolute error: " << max_error << '\n';
    if (max_error > 0.005f) throw std::runtime_error("GPU OpenSimplex2 differs from CPU");

    float rms = 0.0f, change = 0.0f;
    std::vector<float> cuda_basis_values(width * height);
    float max_basis_difference = 0.0f;
    for (float time : {0.2f, 20.0f}) {
        launchTensorBasisNoise(rows, columns, padded, field, width, height,
                               padded_width, padded_height, time, seed);
        check(cudaGetLastError());
        check(cudaMemcpy(values.data(), field, bytes, cudaMemcpyDeviceToHost));

        launchCudaBasisNoise(rows, columns, padded, field, width, height,
                             padded_width, padded_height, time, seed);
        check(cudaGetLastError());
        check(cudaMemcpy(cuda_basis_values.data(), field, bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < values.size(); ++i) {
            const float v = values[i];
            if (!std::isfinite(v) || v < -1.0f || v > 1.0f)
                throw std::runtime_error("Tensor noise out of range");
            if (!std::isfinite(cuda_basis_values[i]))
                throw std::runtime_error("CUDA-core basis noise is nonfinite");
            max_basis_difference = std::max(max_basis_difference,
                                           std::abs(v - cuda_basis_values[i]));
            rms += v * v;
            if (time > 1.0f) change += std::abs(v - previous[i]);
        }
        previous = values;
    }
    rms = std::sqrt(rms / (2 * values.size()));
    std::cout << "Tensor field RMS: " << rms << ", mean absolute temporal change: "
              << change / values.size() << '\n';
    std::cout << "WMMA vs CUDA-core basis max absolute difference: "
              << max_basis_difference << '\n';
    if (max_basis_difference > 0.001f)
        throw std::runtime_error("Tensor and CUDA-core basis fields differ");
    if (rms < 0.01f || change / values.size() < 0.01f)
        throw std::runtime_error("Tensor noise is constant or nearly zero");

    check(cudaFree(field));
    check(cudaFree(rows));
    check(cudaFree(columns));
    check(cudaFree(padded));
}
