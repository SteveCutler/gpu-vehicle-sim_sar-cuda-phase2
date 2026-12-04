#include "fluid/NoiseCuda.hpp"
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_runtime.h>

namespace {

// OpenSimplex2 3D gradient table and sampling equations adapted from the
// project's MIT-licensed FastNoiseLite.h (Copyright 2023 Jordan Peck and contributors).
// The scalar GPU mode uses the same seed, frequency and elapsed time as FluidGrid.
__device__ __constant__ float gradients3d[256] = {
    0, 1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0,
    1, 0, 1, 0, -1, 0, 1, 0, 1, 0, -1, 0, -1, 0, -1, 0,
    1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0, 0,
    0, 1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0,
    1, 0, 1, 0, -1, 0, 1, 0, 1, 0, -1, 0, -1, 0, -1, 0,
    1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0, 0,
    0, 1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0,
    1, 0, 1, 0, -1, 0, 1, 0, 1, 0, -1, 0, -1, 0, -1, 0,
    1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0, 0,
    0, 1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0,
    1, 0, 1, 0, -1, 0, 1, 0, 1, 0, -1, 0, -1, 0, -1, 0,
    1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0, 0,
    0, 1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0,
    1, 0, 1, 0, -1, 0, 1, 0, 1, 0, -1, 0, -1, 0, -1, 0,
    1, 1, 0, 0, -1, 1, 0, 0, 1, -1, 0, 0, -1, -1, 0, 0,
    1, 1, 0, 0, 0, -1, 1, 0, -1, 1, 0, 0, 0, -1, -1, 0,
};

__device__ __forceinline__ float gradient(int seed, int i, int j, int k,
                                           float x, float y, float z) {
    unsigned int h = static_cast<unsigned int>(seed ^ i ^ j ^ k) * 0x27d4eb2du;
    int hash = static_cast<int>(h);
    hash ^= hash >> 15;
    hash &= 63 << 2;
    return x * gradients3d[hash] + y * gradients3d[hash | 1] + z * gradients3d[hash | 2];
}

__device__ float open_simplex_2_3d(float x, float y, float z, int seed) {
    constexpr int prime_x = 501125321;
    constexpr int prime_y = 1136930381;
    constexpr int prime_z = 1720413743;

    const float r = (x + y + z) * (2.0f / 3.0f);
    x = r - x;
    y = r - y;
    z = r - z;

    int i = x >= 0 ? static_cast<int>(x + 0.5f) : static_cast<int>(x - 0.5f);
    int j = y >= 0 ? static_cast<int>(y + 0.5f) : static_cast<int>(y - 0.5f);
    int k = z >= 0 ? static_cast<int>(z + 0.5f) : static_cast<int>(z - 0.5f);
    float x0 = x - i;
    float y0 = y - j;
    float z0 = z - k;

    int x_sign = static_cast<int>(-1.0f - x0) | 1;
    int y_sign = static_cast<int>(-1.0f - y0) | 1;
    int z_sign = static_cast<int>(-1.0f - z0) | 1;
    float ax0 = x_sign * -x0;
    float ay0 = y_sign * -y0;
    float az0 = z_sign * -z0;

    i = static_cast<int>(static_cast<unsigned int>(i) * static_cast<unsigned int>(prime_x));
    j = static_cast<int>(static_cast<unsigned int>(j) * static_cast<unsigned int>(prime_y));
    k = static_cast<int>(static_cast<unsigned int>(k) * static_cast<unsigned int>(prime_z));

    float value = 0;
    float a = (0.6f - x0 * x0) - (y0 * y0 + z0 * z0);
    for (int l = 0; ; ++l) {
        if (a > 0) {
            value += (a * a) * (a * a) * gradient(seed, i, j, k, x0, y0, z0);
        }

        float b = a + 1;
        int i1 = i, j1 = j, k1 = k;
        float x1 = x0, y1 = y0, z1 = z0;
        if (ax0 >= ay0 && ax0 >= az0) {
            x1 += x_sign;
            b -= x_sign * 2 * x1;
            i1 -= x_sign * prime_x;
        } else if (ay0 > ax0 && ay0 >= az0) {
            y1 += y_sign;
            b -= y_sign * 2 * y1;
            j1 -= y_sign * prime_y;
        } else {
            z1 += z_sign;
            b -= z_sign * 2 * z1;
            k1 -= z_sign * prime_z;
        }
        if (b > 0) {
            value += (b * b) * (b * b) * gradient(seed, i1, j1, k1, x1, y1, z1);
        }
        if (l == 1) break;

        ax0 = 0.5f - ax0;
        ay0 = 0.5f - ay0;
        az0 = 0.5f - az0;
        x0 = x_sign * ax0;
        y0 = y_sign * ay0;
        z0 = z_sign * az0;
        a += (0.75f - ax0) - (ay0 + az0);
        i += (x_sign >> 1) & prime_x;
        j += (y_sign >> 1) & prime_y;
        k += (z_sign >> 1) & prime_z;
        x_sign = -x_sign;
        y_sign = -y_sign;
        z_sign = -z_sign;
        seed = ~seed;
    }
    return value * 32.69428253173828125f;
}

__global__ void simplex_noise_kernel(float* output, std::size_t width,
                                      std::size_t height, float time,
                                      float frequency, int seed) {
    const std::size_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= width * height) return;
    const float x = static_cast<float>(id % width) * frequency;
    const float y = static_cast<float>(id / width) * frequency;
    const float z = time * frequency;
    output[id] = open_simplex_2_3d(x, y, z, seed);
}

// A separable, time-varying Fourier field: N[y,x] = 0.16 * A[y,0:16] B[0:16,x].
// This is an alternative noise model, not a numerically equivalent OpenSimplex2 port.
// Its dense matrix product is executed by FP16 Tensor Cores with FP32 accumulation.
__global__ void tensor_basis_row_kernel(__half* basis, std::size_t padded_height,
                                       float time, int seed) {
    const std::size_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= padded_height * 16) return;
    const int term = static_cast<int>(id % 16);
    const float y = static_cast<float>(id / 16);
    const float theta = (term + 0.5f) * (6.28318530718f / 16.0f);
    const float frequency = 0.10f + 0.004f * (term % 5);
    const float phase = 0.073f * static_cast<float>(seed) + term * 1.813f;
    basis[id] = __float2half(sinf(y * frequency * cosf(theta) +
                                 time * (0.11f + 0.009f * term) + phase));
}

__global__ void tensor_basis_column_kernel(__half* basis, std::size_t padded_width,
                                       float time, int seed) {
    const std::size_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= padded_width * 16) return;
    const int term = static_cast<int>(id / padded_width);
    const float x = static_cast<float>(id % padded_width);
    const float theta = (term + 0.5f) * (6.28318530718f / 16.0f);
    const float frequency = 0.10f + 0.004f * (term % 5);
    const float phase = 0.039f * static_cast<float>(seed) - term * 0.97f;
    basis[id] = __float2half(cosf(x * frequency * sinf(theta) -
                                 time * (0.07f + 0.003f * term) + phase));
}

__global__ void tensor_noise_matmul_kernel(const __half* a, const __half* b,
                                            float* output, std::size_t padded_width) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_tile;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_tile;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accum;
    wmma::fill_fragment(accum, 0.0f);
    wmma::load_matrix_sync(a_tile, a + blockIdx.y * 16 * 16, 16);
    wmma::load_matrix_sync(b_tile, b + blockIdx.x * 16, static_cast<int>(padded_width));
    wmma::mma_sync(accum, a_tile, b_tile, accum);
    wmma::store_matrix_sync(output + blockIdx.y * 16 * padded_width + blockIdx.x * 16,
                            accum, static_cast<int>(padded_width), wmma::mem_row_major);
#else
    // A binary built only for older SMs must fail rather than use uninitialized noise.
    asm("trap;");
#endif
}

// Reference for the same A[height,16] * B[16,width] product as the WMMA path.
// Inputs stay FP16 and the 16 products accumulate in FP32 on CUDA cores.
__global__ void cuda_noise_matmul_kernel(const __half* a, const __half* b,
                                          float* output, std::size_t padded_width,
                                          std::size_t padded_height) {
    const std::size_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= padded_width * padded_height) return;
    const std::size_t row = id / padded_width;
    const std::size_t col = id % padded_width;

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        sum = fmaf(__half2float(a[row * 16 + k]),
                   __half2float(b[k * padded_width + col]), sum);
    }
    output[id] = sum;
}

__global__ void compact_tensor_noise_kernel(const float* padded, float* output,
                                              std::size_t width, std::size_t height,
                                              std::size_t padded_width) {
    const std::size_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= width * height) return;
    const float value = 0.16f * padded[(id / width) * padded_width + (id % width)];
    output[id] = fminf(1.0f, fmaxf(-1.0f, value));
}

} // namespace

void launchSimplexNoise(float* output, std::size_t width, std::size_t height,
                        float sample_time, float frequency, int seed, cudaStream_t stream) {
    constexpr int threads = 256;
    simplex_noise_kernel<<<(width * height + threads - 1) / threads,
                       threads, 0, stream>>>(
    output, width, height, sample_time, frequency, seed);
}

void launchBasisNoise(__half* basis_x, __half* basis_y, float* padded_output,
                      float* output, std::size_t width, std::size_t height,
                      std::size_t padded_width, std::size_t padded_height,
                      float sample_time, int seed, bool use_tensor_cores,
                      cudaStream_t stream) {
    constexpr int threads = 256;
    tensor_basis_row_kernel<<<(padded_height * 16 + threads - 1) / threads, threads, 0, stream>>>(
        basis_x, padded_height, sample_time, seed);
    tensor_basis_column_kernel<<<(padded_width * 16 + threads - 1) / threads, threads, 0, stream>>>(
        basis_y, padded_width, sample_time, seed);
    if (use_tensor_cores) {
        // One warp per 16x16 output tile, K=16.
        tensor_noise_matmul_kernel<<<dim3(padded_width / 16, padded_height / 16), 32, 0, stream>>>(
            basis_x, basis_y, padded_output, padded_width);
    } else {
        cuda_noise_matmul_kernel<<<
            (padded_width * padded_height + threads - 1) / threads,
            threads, 0, stream>>>(basis_x, basis_y, padded_output,
                                  padded_width, padded_height);
    }
    compact_tensor_noise_kernel<<<(width * height + threads - 1) / threads, threads, 0, stream>>>(
        padded_output, output, width, height, padded_width);
}

void launchTensorBasisNoise(__half* basis_x, __half* basis_y, float* padded_output,
                            float* output, std::size_t width, std::size_t height,
                            std::size_t padded_width, std::size_t padded_height,
                            float sample_time, int seed, cudaStream_t stream) {
    launchBasisNoise(basis_x, basis_y, padded_output, output, width, height,
                     padded_width, padded_height, sample_time, seed, true, stream);
}

void launchCudaBasisNoise(__half* basis_x, __half* basis_y, float* padded_output,
                          float* output, std::size_t width, std::size_t height,
                          std::size_t padded_width, std::size_t padded_height,
                          float sample_time, int seed, cudaStream_t stream) {
    launchBasisNoise(basis_x, basis_y, padded_output, output, width, height,
                     padded_width, padded_height, sample_time, seed, false, stream);
}
