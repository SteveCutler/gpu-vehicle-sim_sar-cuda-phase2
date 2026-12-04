#include "vehicle/CUDA_simulation.hpp"
#include "fluid/NoiseCuda.hpp"
#include <algorithm>
#include <cmath>
#include <nvtx3/nvToolsExt.h>
#include <stdexcept>
#include <utility>

namespace {

void fluidCheck(cudaError_t error) {
    if(error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}
#define FLUID_CHECK(call) fluidCheck(call)

__device__ float clamp_value(float value, float low, float high) {
    return fminf(high, fmaxf(low, value));
}

__device__ float density_sample(std::size_t i, const float *m_density_b) {
    const float density = m_density_b[i];
    return clamp_value(density, 0.f, 1.f);
}

__global__ void calc_vel_kernel(const float *m_noise, float *m_u_velocity, float *m_v_velocity,
                                float m_curl_mult, float dt, std::size_t m_width,
                                std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1 || x == 0 || x >= m_width - 1) return;

    float xl = m_noise[index - 1];
    float xr = m_noise[index + 1];
    float yt = m_noise[index - m_width];
    float yb = m_noise[index + m_width];

    float dx = (xr - xl) / 2;
    float dy = (yb - yt) / 2;

    m_u_velocity[index] += (-dy * m_curl_mult * dt);
    m_v_velocity[index] += (dx * m_curl_mult * dt);
}

__global__ void advect_vel_kernel(const float *m_u_velocity_prev, const float *m_v_velocity_prev,
                                  float *m_u_velocity, float *m_v_velocity,
                                  const float *m_density_b, float m_vel_decay, float m_drift,
                                  float m_buoyancy, float dt, std::size_t m_width,
                                  std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1) return;
    std::size_t row = y * m_width;

    // addition calculations are cheap for CPU
    std::size_t i = row + x;

    // index velocity
    float old_u_vel = m_u_velocity_prev[i];
    float old_v_vel = m_v_velocity_prev[i];

    // removed modulo and multiplicatin operations happening for every cell

    // backwards location lookup
    float new_u_pos = x - old_u_vel * dt;
    float new_v_pos = y - old_v_vel * dt;

    // finding 4 corners for bilinear interpolation, clamping in boundaries
    float x_sample = clamp_value(new_u_pos, 1.0f, m_width - 2.0f);
    float y_sample = clamp_value(new_v_pos, 1.0f, m_height - 2.0f);

    std::size_t x_floor = floorf(x_sample);
    std::size_t x_high = x_floor + 1;
    std::size_t y_floor = floorf(y_sample);
    std::size_t y_high = y_floor + 1;

    // finding values at corners
    std::size_t tl_index = x_floor + y_floor * m_width;
    std::size_t tr_index = x_high + y_floor * m_width;
    std::size_t bl_index = x_floor + y_high * m_width;
    std::size_t br_index = x_high + y_high * m_width;

    float tl_u = m_u_velocity_prev[tl_index];
    float tr_u = m_u_velocity_prev[tr_index];
    float bl_u = m_u_velocity_prev[bl_index];
    float br_u = m_u_velocity_prev[br_index];

    float tl_v = m_v_velocity_prev[tl_index];
    float tr_v = m_v_velocity_prev[tr_index];
    float bl_v = m_v_velocity_prev[bl_index];
    float br_v = m_v_velocity_prev[br_index];

    // distance from edges
    float dx = x_sample - x_floor;
    float dy = y_sample - y_floor;

    // weighting calculations
    float tl_weight = (1 - dx) * (1 - dy);
    float tr_weight = dx * (1 - dy);
    float bl_weight = (1 - dx) * dy;
    float br_weight = dx * dy;

    float new_u_vel =
        (tl_u * tl_weight + tr_u * tr_weight + bl_u * bl_weight + br_u * br_weight) * m_vel_decay;
    float new_v_vel =
        (tl_v * tl_weight + tr_v * tr_weight + bl_v * bl_weight + br_v * br_weight) * m_vel_decay;
    new_u_vel -= m_drift * density_sample(i, m_density_b) * dt;
    new_v_vel -= m_buoyancy * density_sample(i, m_density_b) * dt;

    m_u_velocity[i] = new_u_vel;
    m_v_velocity[i] = new_v_vel;
}

__global__ void diffuse_vel_kernel(const float *m_u_velocity_prev, const float *m_v_velocity_prev,
                                   float *m_u_velocity, float *m_v_velocity, float m_viscosity,
                                   float dt, std::size_t m_width, std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1 || x == 0 || x >= m_width - 1) return;
    std::size_t row = y * m_width;

    // calculate indexx
    std::size_t i = row + x;

    // calc corner indices

    std::size_t l_index = i - 1;
    std::size_t r_index = i + 1;
    std::size_t u_index = i - m_width;
    std::size_t d_index = i + m_width;

    // getting data for laplacian
    float left_u = m_u_velocity_prev[l_index];
    float right_u = m_u_velocity_prev[r_index];
    float up_u = m_u_velocity_prev[u_index];
    float down_u = m_u_velocity_prev[d_index];
    float center_u = m_u_velocity_prev[i];

    float left_v = m_v_velocity_prev[l_index];
    float right_v = m_v_velocity_prev[r_index];
    float up_v = m_v_velocity_prev[u_index];
    float down_v = m_v_velocity_prev[d_index];
    float center_v = m_v_velocity_prev[i];

    // calculate laplacian
    float lap_u = left_u + right_u + up_u + down_u - (4 * center_u);
    float lap_v = left_v + right_v + up_v + down_v - (4 * center_v);

    // calculate and write new density
    float new_u_vel = m_u_velocity_prev[i] + m_viscosity * lap_u * dt;
    float new_v_vel = m_v_velocity_prev[i] + m_viscosity * lap_v * dt;

    m_u_velocity[i] = new_u_vel;
    m_v_velocity[i] = new_v_vel;
}

__global__ void divergence_kernel(const float *m_u_velocity, const float *m_v_velocity,
                                  float *m_divergence, std::size_t m_width, std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1 || x == 0 || x >= m_width - 1) return;

    float xl = m_u_velocity[index - 1];
    float xr = m_u_velocity[index + 1];
    float yt = m_v_velocity[index - m_width];
    float yb = m_v_velocity[index + m_width];

    float div = ((xr - xl) * .5) + ((yb - yt) * .5);

    m_divergence[index] = div;
}

__global__ void pressure_kernel(const float *m_pressure_prev, 
                                const float *m_divergence,
                                float *m_pressure, 
                                std::size_t m_width, 
                                std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1 || x == 0 || x >= m_width - 1) return;

    float xl = m_pressure_prev[index - 1];
    float xr = m_pressure_prev[index + 1];
    float yt = m_pressure_prev[index - m_width];
    float yb = m_pressure_prev[index + m_width];

    float pressure = (xl + xr + yt + yb - m_divergence[index]) * 0.25f;

    m_pressure[index] = pressure;
}

// Each border thread recomputes the nearest interior Jacobi output. This
// reproduces fused_boundaries_kernel without depending on same-launch writes.
__global__ void pressure_with_boundaries_kernel(
    const float* pressure_prev, const float* divergence, float* pressure,
    std::size_t width, std::size_t height)
{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;

    std::size_t x = index % width;
    std::size_t y = index / width;
    if (x == 0) x = 1;
    else if (x == width - 1) x = width - 2;
    if (y == 0) y = 1;
    else if (y == height - 1) y = height - 2;

    const std::size_t i = y * width + x;
    const float xl = pressure_prev[i - 1];
    const float xr = pressure_prev[i + 1];
    const float yt = pressure_prev[i - width];
    const float yb = pressure_prev[i + width];
    pressure[index] = (xl + xr + yt + yb - divergence[i]) * 0.25f;
}

__global__ void pressure_kernel_tiled(
    const float* pressure_prev, 
    const float* divergence,
    float* pressure, 
    std::size_t width, 
    std::size_t height) {

    // shared memory tile def, 1 halo cell on each side so +2 per dimension
    extern __shared__ float tile[];
    
    // offsets
    std::size_t glob_offset_x = blockDim.x * blockIdx.x;
    std::size_t glob_offset_y = blockDim.y * blockIdx.y;

    //tile sizing
    std::size_t tile_cols = blockDim.x + 2;
    std::size_t tile_rows = blockDim.y + 2;
    
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;

    //Nested loop, raking threads over tile dimensions
    //Write the values to the tile
    //some threads do 2 loads from global memory and we load corners

    //y major loop
    for(int y = tid_y; y < tile_rows; y += blockDim.y){
        for(int x = tid_x; x < tile_cols; x += blockDim.x){

            std::size_t glob_y = y + glob_offset_y;
            std::size_t glob_x = x + glob_offset_x;

            //save 0 outside
            if(glob_y < height && glob_x < width){
                tile[y * tile_cols + x] = pressure_prev[glob_y * width + glob_x];
            }else{
                tile[y * tile_cols + x] = 0.f;
            }

        }
    }

    __syncthreads();

    //PRESSURE SOLVE

    std::size_t g_x = glob_offset_x + tid_x + 1;
    std::size_t g_y = glob_offset_y + tid_y + 1;

    if (g_x >= width - 1 || g_y >= height - 1) return;

    std::size_t index = g_y * width + g_x;
    std::size_t center_x = tid_x + 1;
    std::size_t center_y = tid_y + 1;

    float xl = tile[center_y * tile_cols + center_x - 1];
    float xr = tile[center_y * tile_cols + center_x + 1];
    float yt = tile[(center_y - 1) * tile_cols + center_x];
    float yb = tile[(center_y + 1) * tile_cols + center_x];

    pressure[index] = (xl + xr + yt + yb - divergence[index]) * 0.25f;

}

__global__ void pressure_kernel_temporal(
    const float* pressure_prev, 
    const float* divergence,
    float* pressure, 
    std::size_t width, 
    std::size_t height) {

    // two iteration temporal blocking requires 2 shared memory tiles
    // made same size to simplify coordinate calculations - although this is a slight waste
    __shared__ float large_tile[20][20];
    __shared__ float small_tile[20][20];
    
    // offsets
    int glob_offset_x = blockDim.x * blockIdx.x;
    int glob_offset_y = blockDim.y * blockIdx.y;

    //tile sizing
    std::size_t large_tile_cols = blockDim.x + 4;
    std::size_t large_tile_rows = blockDim.y + 4;
    std::size_t small_tile_cols = blockDim.x + 2;
    std::size_t small_tile_rows = blockDim.y + 2;
    
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;

    //LOAD LARGE TILE
    //Nested loop, raking threads over tile dimensions
    //Write the values to the tile
    //some threads do 2 loads from global memory and we load corners

    //y major loop
    for(int y = tid_y; y < large_tile_rows; y += blockDim.y){
        for(int x = tid_x; x < large_tile_cols; x += blockDim.x){

            int glob_y = y + glob_offset_y - 1;
            int glob_x = x + glob_offset_x - 1;

            //save 0 outside
            if(glob_y < height && glob_x < width
            && glob_y >= 0 && glob_x >= 0){
                large_tile[y][x] = pressure_prev[glob_y * width + glob_x];
            }else{
                large_tile[y][x] = 0.f;
            }

        }
    }

    __syncthreads();

    //PRESSURE SOLVE SMALL TILE LOOP

    for(int y = tid_y + 1; y <= small_tile_rows; y += blockDim.y){
        for(int x = tid_x + 1; x <= small_tile_cols; x += blockDim.x){
            
            int glob_y = y + glob_offset_y - 1;
            int glob_x = x + glob_offset_x - 1;
            
            //OOB check
            if (glob_x < width - 1 && glob_y < height - 1 &&
            glob_x > 0 && glob_y > 0){
            
            std::size_t index = glob_y * width + glob_x;

            float xl = large_tile[y][x - 1];
            float xr = large_tile[y][x + 1];
            float yt = large_tile[(y - 1)][x];
            float yb = large_tile[(y + 1)][x];

            small_tile[y][x] = (xl + xr + yt + yb - divergence[index]) * 0.25f;

            
            }
        }
    }
    __syncthreads();

    //APPLY BOUNDARY CONDITIONS
    //x boundaries
    for(int y = tid_y + 1; y <= small_tile_rows; y += blockDim.y){
        for(int x = tid_x + 1; x <= small_tile_cols; x += blockDim.x){

            int g_x = x + glob_offset_x - 1;
            int g_y = y + glob_offset_y - 1;

            if(g_y > 0 && g_y < height - 1){

                if(g_x == 0){
                    small_tile[y][x] = small_tile[y][x+1];
                }
                if(g_x == width - 1){
                    small_tile[y][x] = small_tile[y][x-1];
                }

            }
        }
    }

    __syncthreads();

    //y boundaries

    for(int y = tid_y + 1; y <= small_tile_rows; y += blockDim.y){
        for(int x = tid_x + 1; x <= small_tile_cols; x += blockDim.x){

            int g_x = x + glob_offset_x - 1;
            int g_y = y + glob_offset_y - 1;

            //includes corners
            if(g_x >= 0 && g_x < width){

                if(g_y == 0){
                    small_tile[y][x] = small_tile[y+1][x];
                }
                if(g_y == height - 1){
                    small_tile[y][x] = small_tile[y-1][x];
                }

            }
        }
    }

    __syncthreads();



    //DO SECOND SOLVE

    std::size_t g_x = glob_offset_x + tid_x + 1;
    std::size_t g_y = glob_offset_y + tid_y + 1;
    std::size_t index = g_y * width + g_x;

    //OOB check

    if (g_x < width - 1 && g_y < height - 1){
        
            std::size_t center_x = tid_x + 2;
            std::size_t center_y = tid_y + 2;
        
            float xl = small_tile[center_y][center_x - 1];
            float xr = small_tile[center_y][center_x + 1];
            float yt = small_tile[(center_y - 1)][center_x];
            float yb = small_tile[(center_y + 1)][center_x];
            
            pressure[index] = (xl + xr + yt + yb - divergence[index]) * 0.25f;
    }

}


__global__ void project_kernel(const float *m_pressure, float *m_u_velocity, float *m_v_velocity,
                               std::size_t m_width, std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1 || x == 0 || x >= m_width - 1) return;

    float xl = m_pressure[index - 1];
    float xr = m_pressure[index + 1];
    float yt = m_pressure[index - m_width];
    float yb = m_pressure[index + m_width];

    float pres_x = (xr - xl) / 2.f;
    float pres_y = (yb - yt) / 2.f;

    m_u_velocity[index] -= pres_x;
    m_v_velocity[index] -= pres_y;
}

__global__ void diffuse_kernel(float a, const float *source, const float *current, float *next,
                               std::size_t m_width, std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1 || x == 0 || x >= m_width - 1) return;
    std::size_t row = y * m_width;

    const float denominator = 1.f + 4.f * a;

    const std::size_t i = row + x;

    const float neighbourSum =
        current[i - 1] + current[i + 1] + current[i - m_width] + current[i + m_width];

    next[i] = (source[i] + a * neighbourSum) / denominator;
}

// Produce the Jacobi result and its scalar boundary values in one graph node.
// Each edge cell recomputes the result for its nearest interior cell, matching
// the separate boundary kernel without reading another thread's output.
__global__ void diffuse_with_boundaries_kernel(
    float a, const float* source, const float* current, float* next,
    std::size_t width, std::size_t height)
{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;

    std::size_t x = index % width;
    std::size_t y = index / width;
    if (x == 0) x = 1;
    else if (x == width - 1) x = width - 2;
    if (y == 0) y = 1;
    else if (y == height - 1) y = height - 2;

    const std::size_t i = y * width + x;
    const float denominator = 1.f + 4.f * a;
    const float neighbourSum =
        current[i - 1] + current[i + 1] +
        current[i - width] + current[i + width];
    next[index] = (source[i] + a * neighbourSum) / denominator;
}

__global__ void advect_decay_kernel(const float *m_u_velocity, const float *m_v_velocity,
                                    const float *source, float *dest, float m_decay, float dt,
                                    std::size_t m_width, std::size_t m_height) {
    // One thread per grid cell.
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= m_width * m_height) return;
    std::size_t x = index % m_width;
    std::size_t y = index / m_width;
    if(y == 0 || y >= m_height - 1) return;
    std::size_t row = y * m_width;

    std::size_t i = row + x;
    // index velocity
    float v_vel = m_v_velocity[i];
    float u_vel = m_u_velocity[i];

    // backwards location lookup
    float new_x = clamp_value((x - u_vel * dt), 1.f, m_width - 2.f);
    float new_y = clamp_value((y - v_vel * dt), 1.f, m_height - 2.f);

    // finding 4 corners for bilinear interpolation, clamping in boundaries
    std::size_t x_low = floorf(new_x);
    std::size_t x_high = x_low + 1;
    std::size_t y_low = floorf(new_y);
    std::size_t y_high = y_low + 1;

    // finding values at corners
    float tl = source[x_low + y_low * m_width];
    float tr = source[x_high + y_low * m_width];
    float bl = source[x_low + y_high * m_width];
    float br = source[x_high + y_high * m_width];

    // distance from edges
    float dx = new_x - x_low;
    float dy = new_y - y_low;

    // weighting calculations
    float tl_weight = (1 - dx) * (1 - dy);
    float tr_weight = dx * (1 - dy);
    float bl_weight = (1 - dx) * dy;
    float br_weight = dx * dy;

    float new_dens = tl * tl_weight + tr * tr_weight + bl * bl_weight + br * br_weight;

    dest[i] = new_dens * m_decay;
}

__global__ void vel_boundaries_y_kernel(float *m_u_velocity, float *m_v_velocity,
                                        std::size_t m_width, std::size_t m_height) {
    std::size_t y = blockIdx.x * blockDim.x + threadIdx.x;
    if(y >= m_height) return;
    std::size_t b_l = y * m_width;
    std::size_t b_r = (m_width - 1) + y * m_width;

    // horizontal vel 0
    m_u_velocity[b_l] = 0.f;
    m_u_velocity[b_r] = 0.f;
    // vertical vel refers to neighbour
    m_v_velocity[b_l] = m_v_velocity[b_l + 1];
    m_v_velocity[b_r] = m_v_velocity[b_r - 1];
}

__global__ void vel_boundaries_x_kernel(float *m_u_velocity, float *m_v_velocity,
                                        std::size_t m_width, std::size_t m_height) {
    std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if(x >= m_width) return;
    std::size_t b_t = x;
    std::size_t b_b = x + (m_height - 1) * m_width;

    // vertical vel refers to neighbour
    m_u_velocity[b_t] = m_u_velocity[b_t + m_width];
    m_u_velocity[b_b] = m_u_velocity[b_b - m_width];
    // vertical vel 0
    m_v_velocity[b_t] = 0.f;
    m_v_velocity[b_b] = 0.f;
}

__global__ void pressure_boundaries_y_kernel(float *m_pressure, std::size_t m_width,
                                             std::size_t m_height) {
    std::size_t y = blockIdx.x * blockDim.x + threadIdx.x;
    if(y >= m_height) return;
    std::size_t b_l = y * m_width;
    std::size_t b_r = (m_width - 1) + y * m_width;

    // pressure refers to x
    m_pressure[b_l] = m_pressure[b_l + 1];
    m_pressure[b_r] = m_pressure[b_r - 1];
}

__global__ void pressure_boundaries_x_kernel(float *m_pressure, std::size_t m_width,
                                             std::size_t m_height) {
    std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if(x >= m_width) return;
    std::size_t b_t = x;
    std::size_t b_b = x + (m_height - 1) * m_width;

    // refers to vertical neighbour
    m_pressure[b_t] = m_pressure[b_t + m_width];
    m_pressure[b_b] = m_pressure[b_b - m_width];
}

__global__ void scalar_boundaries_y_kernel(float *field, std::size_t m_width,
                                           std::size_t m_height) {
    std::size_t y = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if(y >= m_height - 1) return;
    const std::size_t row = y * m_width;
    field[row] = field[row + 1];
    field[row + m_width - 1] = field[row + m_width - 2];
}

__global__ void scalar_boundaries_x_kernel(float *field, std::size_t m_width,
                                           std::size_t m_height) {
    std::size_t x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if(x >= m_width - 1) return;
    field[x] = field[x + m_width];
    field[(m_height - 1) * m_width + x] = field[(m_height - 2) * m_width + x];
}

__global__ void scalar_corners_kernel(float *field, std::size_t m_width, std::size_t m_height) {
    // A separate launch makes all edge writes visible before reading corners.
    // top left corner
    field[0] = (field[1] + field[m_width]) * .5f;

    // top right corner
    field[m_width - 1] = (field[(m_width * 2 - 1)] + field[m_width - 2]) * .5f;

    // bottom left corner
    field[m_width * (m_height - 1)] =
        (field[m_width * (m_height - 1) + 1] + field[m_width * (m_height - 2)]) * .5f;

    // bottom right corner
    field[m_width * m_height - 1] =
        (field[m_width * m_height - 2] + field[m_width * m_height - m_width - 1]) * .5f;
}

__global__ void add_source_kernel(float *m_density_b,
                                  std::size_t x, std::size_t y, float size, Vec3 clr,
                                  std::size_t m_width, std::size_t m_height) {
    // Same integer offsets as the CPU loops, including fractional radii.
    int first = static_cast<int>(-size);
    int last = static_cast<int>(size);
    std::size_t side = last - first + 1;
    std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= side * side) return;
    int dx = first + static_cast<int>(index % side);
    int dy = first + static_cast<int>(index / side);
    std::size_t new_y = y + dy;
    std::size_t row = new_y * m_width;
    // new_x
    std::size_t new_x = x + dx;

    if(new_x > 1 && new_x < m_width - 1 && new_y > 1 && new_y < m_height - 1) {

        float dist = (dx * dx) + (dy * dy);
        float rad_sqr = size * size;

        if(dist < rad_sqr) {
            float density_b = clr.z * (rad_sqr - dist) / rad_sqr;

            size_t pos = new_x + row;
            m_density_b[pos] = clamp_value((m_density_b[pos] + density_b), 0.f, 1.f);
        }
    }
}

__global__ void fused_boundaries_kernel(
    float* field, std::size_t width, std::size_t height)
{
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t count = 2 * width + 2 * (height - 2);
    if (i >= count) return;

    std::size_t x, y;

    if (i < width) {                         // top including corners
        x = i; y = 0;
    } else if (i < 2 * width) {              // bottom including corners
        x = i - width; y = height - 1;
    } else if (i < 2 * width + height - 2) { // left excluding corners
        x = 0; y = i - 2 * width + 1;
    } else {                                // right excluding corners
        x = width - 1;
        y = i - (2 * width + height - 2) + 1;
    }

    const std::size_t source_x =
        x == 0 ? 1 : (x == width - 1 ? width - 2 : x);
    const std::size_t source_y =
        y == 0 ? 1 : (y == height - 1 ? height - 2 : y);

    field[y * width + x] = field[source_y * width + source_x];
}

void launch_fused_boundaries(
    float* field, std::size_t width, std::size_t height,
    cudaStream_t stream)
{
    constexpr int threads = 256;
    const std::size_t count = 2 * width + 2 * (height - 2);

    fused_boundaries_kernel<<<
        (count + threads - 1) / threads, threads, 0, stream
    >>>(field, width, height);
    FLUID_CHECK(cudaGetLastError());
}

} // namespace

void CUDA_simulation::init_diffusion_graph() {
    FluidGrid& fluid = env_.fluid_grid;

    if (fluid.m_diffusion_iterations != 20) {
        throw std::runtime_error("Diffusion graph currently requires 20 iterations");
    }

    const std::size_t width = env_.m_width;
    const std::size_t height = env_.m_height;
    const std::size_t bytes = width * height * sizeof(float);
    const int threads = 256;
    const int blocks = (width * height + threads - 1) / threads;

    diffusion_graph_source_ = d_density_b_;
    diffusion_graph_destination_ = d_density_b_prev_;
    diffusion_graph_a_ = fluid.m_diff_co * dt_;

    FLUID_CHECK(cudaStreamCreateWithFlags(
        &diffusion_stream_, cudaStreamNonBlocking));
    FLUID_CHECK(cudaEventCreateWithFlags(
        &diffusion_ready_, cudaEventDisableTiming));
    FLUID_CHECK(cudaEventCreateWithFlags(
        &diffusion_done_, cudaEventDisableTiming));

    cudaGraph_t graph = nullptr;
    FLUID_CHECK(cudaStreamBeginCapture(
        diffusion_stream_, cudaStreamCaptureModeGlobal));

    FLUID_CHECK(cudaMemcpyAsync(
        diffusion_graph_destination_, diffusion_graph_source_, bytes,
        cudaMemcpyDeviceToDevice, diffusion_stream_));

    float* current = diffusion_graph_destination_;
    float* next = d_diffusion_scratch_;

    for (std::size_t i = 0; i < fluid.m_diffusion_iterations; ++i) {
        if (config_.fuse_diffusion_boundaries) {
            diffuse_with_boundaries_kernel<<<blocks, threads, 0, diffusion_stream_>>>(
                diffusion_graph_a_, diffusion_graph_source_,
                current, next, width, height);
        } else {
            diffuse_kernel<<<blocks, threads, 0, diffusion_stream_>>>(
                diffusion_graph_a_, diffusion_graph_source_,
                current, next, width, height);
            scalar_boundaries(next, diffusion_stream_);
        }
        FLUID_CHECK(cudaGetLastError());
        std::swap(current, next);
    }

    FLUID_CHECK(cudaStreamEndCapture(diffusion_stream_, &graph));
    FLUID_CHECK(cudaGraphInstantiate(&diffusion_exec_, graph, 0));
    FLUID_CHECK(cudaGraphDestroy(graph));
}

void CUDA_simulation::init_pressure_graphs() {
    const std::size_t width = env_.m_width;
    const std::size_t height = env_.m_height;
    const std::size_t iterations = env_.fluid_grid.m_pressure_iter;

    if (iterations != 20) {
        throw std::runtime_error("Pressure graphs currently require 20 iterations");
    }

    const int threads = 256;
    const int blocks = static_cast<int>(
        (width * height + threads - 1) / threads
    );
    const int y_blocks = static_cast<int>(
        (height + threads - 1) / threads
    );
    const int x_blocks = static_cast<int>(
        (width + threads - 1) / threads
    );

    pressure_graph_write_[0] = d_pressure_;
    pressure_graph_read_[0] = d_pressure_prev_;
    pressure_graph_write_[1] = d_pressure_prev_;
    pressure_graph_read_[1] = d_pressure_;

    FLUID_CHECK(cudaStreamCreateWithFlags(
        &pressure_stream_, cudaStreamNonBlocking
    ));
    FLUID_CHECK(cudaEventCreateWithFlags(
        &pressure_ready_, cudaEventDisableTiming
    ));
    FLUID_CHECK(cudaEventCreateWithFlags(
        &pressure_done_, cudaEventDisableTiming
    ));

    for (int variant = 0; variant < 2; ++variant) {
        float* write = pressure_graph_write_[variant];
        float* read = pressure_graph_read_[variant];

        cudaGraph_t graph = nullptr;
        FLUID_CHECK(cudaStreamBeginCapture(
            pressure_stream_, cudaStreamCaptureModeGlobal
        ));

        divergence_kernel<<<blocks, threads, 0, pressure_stream_>>>(
            d_u_, d_v_, d_divergence_, width, height
        );
        FLUID_CHECK(cudaGetLastError());

        for (std::size_t k = 0; k < iterations; ++k) {
            if (config_.fuse_pressure_boundaries) {
                pressure_with_boundaries_kernel<<<blocks, threads, 0, pressure_stream_>>>(
                    read, d_divergence_, write, width, height
                );
            } else {
                pressure_kernel<<<blocks, threads, 0, pressure_stream_>>>(
                    read, d_divergence_, write, width, height
                );
                launch_fused_boundaries(write, width, height, pressure_stream_);
            }
            FLUID_CHECK(cudaGetLastError());

            std::swap(write, read);
        }

        // Match the additional swap and boundary pass at the end of
        // project_step_global(). These swaps affect local pointers only.
        std::swap(write, read);

        launch_fused_boundaries(write, width, height, pressure_stream_);

        project_kernel<<<blocks, threads, 0, pressure_stream_>>>(
            write, d_u_, d_v_, width, height
        );
        FLUID_CHECK(cudaGetLastError());

        vel_boundaries_y_kernel<<<
            y_blocks, threads, 0, pressure_stream_
        >>>(d_u_, d_v_, width, height);
        FLUID_CHECK(cudaGetLastError());

        vel_boundaries_x_kernel<<<
            x_blocks, threads, 0, pressure_stream_
        >>>(d_u_, d_v_, width, height);
        FLUID_CHECK(cudaGetLastError());

        FLUID_CHECK(cudaStreamEndCapture(pressure_stream_, &graph));
        FLUID_CHECK(cudaGraphInstantiate(&pressure_exec_[variant], graph, 0));
        FLUID_CHECK(cudaGraphDestroy(graph));
    }
}

void CUDA_simulation::project_step_global_graph() {
    if (env_.fluid_grid.m_pressure_iter != 20) {
        throw std::runtime_error("Pressure graph iteration count changed");
    }

    int variant = -1;
    for (int i = 0; i < 2; ++i) {
        if (d_pressure_ == pressure_graph_write_[i] &&
            d_pressure_prev_ == pressure_graph_read_[i]) {
            variant = i;
            break;
        }
    }

    if (variant < 0) {
        throw std::runtime_error("Pressure graph buffer layout changed");
    }

    // Velocity work was submitted on stream 0 before this call.
    FLUID_CHECK(cudaEventRecord(pressure_ready_, 0));
    FLUID_CHECK(cudaStreamWaitEvent(
        pressure_stream_, pressure_ready_, 0
    ));

    FLUID_CHECK(cudaGraphLaunch(
        pressure_exec_[variant], pressure_stream_
    ));

    // Subsequent work on stream 0 needs the projected velocities.
    FLUID_CHECK(cudaEventRecord(pressure_done_, pressure_stream_));
    FLUID_CHECK(cudaStreamWaitEvent(0, pressure_done_, 0));

    // Reproduce the net effect of the swaps in project_step_global().
    // The kernels already captured the appropriate device addresses.
    std::swap(d_pressure_, d_pressure_prev_);
}

void CUDA_simulation::calc_noise(float dt, cudaStream_t stream) {
    FluidGrid &fluid = env_.fluid_grid;
    if (config_.noise == NoiseMode::Cpu) {
        nvtxRangePushA("noise_cpu");
        fluid.calcNoise(dt);
        nvtxRangePop();
        nvtxRangePushA("noise_h2d");
        FLUID_CHECK(cudaMemcpy(d_noise_, fluid.m_noise.data(),
                               env_.m_width * env_.m_height * sizeof(float), cudaMemcpyHostToDevice));
        nvtxRangePop();
        return;
    }

    // Match FluidGrid::calcNoise's time progression without computing host samples.
    fluid.m_elapsed += dt * fluid.m_noiseTimeMult;
    if (config_.noise == NoiseMode::GpuSimplex) {
        nvtxRangePushA("noise_gpu_simplex");
        launchSimplexNoise(d_noise_, env_.m_width, env_.m_height, fluid.m_elapsed,
                           fluid.m_noise_freq, fluid.m_seed, stream);
    } else if (config_.noise == NoiseMode::TensorBasis) {
        nvtxRangePushA("noise_tensor_basis");
        launchTensorBasisNoise(d_noise_basis_x_, d_noise_basis_y_, d_noise_tensor_padded_,
                               d_noise_, env_.m_width, env_.m_height,
                               noise_padded_width_, noise_padded_height_,
                               fluid.m_elapsed, fluid.m_seed, stream);
    } else {
        nvtxRangePushA("noise_tensor_basis_cuda");
        launchCudaBasisNoise(d_noise_basis_x_, d_noise_basis_y_, d_noise_tensor_padded_,
                             d_noise_, env_.m_width, env_.m_height,
                             noise_padded_width_, noise_padded_height_,
                             fluid.m_elapsed, fluid.m_seed, stream);
    }
    FLUID_CHECK(cudaGetLastError());
    nvtxRangePop();
}

void CUDA_simulation::calc_vel(float dt) {
    FluidGrid &fluid = env_.fluid_grid;
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;
    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    calc_vel_kernel<<<blocks, threads>>>(d_noise_, d_u_, d_v_, fluid.m_curl_mult, dt, width,
                                         height);
    FLUID_CHECK(cudaGetLastError());
}

void CUDA_simulation::advect_vel(float dt) {
    FluidGrid &fluid = env_.fluid_grid;
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;
    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    advect_vel_kernel<<<blocks, threads>>>(d_u_prev_, d_v_prev_, d_u_, d_v_, d_density_b_, fluid.m_vel_decay,
                                           fluid.m_drift, fluid.m_buoyancy, dt, width, height);
    FLUID_CHECK(cudaGetLastError());
}

void CUDA_simulation::diffuse_vel(float dt) {
    FluidGrid &fluid = env_.fluid_grid;
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;
    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    diffuse_vel_kernel<<<blocks, threads>>>(d_u_prev_, d_v_prev_, d_u_, d_v_, fluid.m_viscosity, dt,
                                            width, height);
    FLUID_CHECK(cudaGetLastError());
}

void CUDA_simulation::swap_vel() {
    std::swap(d_u_, d_u_prev_);
    std::swap(d_v_, d_v_prev_);
}

void CUDA_simulation::swap_density() {
    std::swap(d_density_b_, d_density_b_prev_);
}

void CUDA_simulation::vel_boundaries() {
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;
    int threads = 256;
    // Keep left/right before top/bottom, as in the CPU implementation.
    vel_boundaries_y_kernel<<<(height + threads - 1) / threads, threads>>>(d_u_, d_v_, width,
                                                                           height);
    FLUID_CHECK(cudaGetLastError());
    vel_boundaries_x_kernel<<<(width + threads - 1) / threads, threads>>>(d_u_, d_v_, width,
                                                                          height);
    FLUID_CHECK(cudaGetLastError());
}

void CUDA_simulation::pressure_boundaries() {
    launch_fused_boundaries(
        d_pressure_, env_.m_width, env_.m_height, 0
    );
}

void CUDA_simulation::scalar_boundaries(float* field, cudaStream_t stream) {
    launch_fused_boundaries(
        field, env_.m_width, env_.m_height, stream
    );
}



void CUDA_simulation::project_step_global() {
    FluidGrid &fluid = env_.fluid_grid;
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;
    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    divergence_kernel<<<blocks, threads>>>(d_u_, 
        d_v_, 
        d_divergence_, 
        width, 
        height);
        FLUID_CHECK(cudaGetLastError());
        
        // Preserve the CPU pressure warm start, iteration count and final swap.
        for(std::size_t k = 0; k < fluid.m_pressure_iter; k++) {
            pressure_kernel<<<blocks, threads>>>(d_pressure_prev_, d_divergence_, d_pressure_, width,
                height);
                FLUID_CHECK(cudaGetLastError());
                pressure_boundaries();
                std::swap(d_pressure_, d_pressure_prev_);
            }
            std::swap(d_pressure_, d_pressure_prev_);
            pressure_boundaries();
            
            project_kernel<<<blocks, threads>>>(d_pressure_, d_u_, d_v_, width, height);
            FLUID_CHECK(cudaGetLastError());
            vel_boundaries();
        }

        void CUDA_simulation::project_step_tiled() {
        
            //calc divergence
            FluidGrid &fluid = env_.fluid_grid;
            std::size_t width = env_.m_width;
            std::size_t height = env_.m_height;
            int threads = 256;
            int blocks = (width * height + threads - 1) / threads;
            divergence_kernel<<<blocks, threads>>>(d_u_, 
                                                    d_v_, 
                                                    d_divergence_, 
                                                    width, 
                                                    height);
            FLUID_CHECK(cudaGetLastError());
        
        
            dim3 tiled_threads(16,16);
            dim3 tiled_blocks((width-2 + tiled_threads.x - 1)/tiled_threads.x,
                    (height-2 + tiled_threads.y - 1)/tiled_threads.y);
        
                    //tile bytes
            std::size_t shared_bytes = (tiled_threads.x + 2) * (tiled_threads.y + 2) * sizeof(float);
            //tiled pressure solve
            for(std::size_t k = 0; k < fluid.m_pressure_iter; k++) {
                pressure_kernel_tiled<<<tiled_blocks, tiled_threads, shared_bytes>>>(d_pressure_prev_, 
                                                    d_divergence_, 
                                                    d_pressure_, 
                                                    width,
                                                    height);
                FLUID_CHECK(cudaGetLastError());
                pressure_boundaries();
                std::swap(d_pressure_, d_pressure_prev_);
            }
            std::swap(d_pressure_, d_pressure_prev_);
            pressure_boundaries();
        
            project_kernel<<<blocks, threads>>>(d_pressure_, d_u_, d_v_, width, height);
            FLUID_CHECK(cudaGetLastError());
            vel_boundaries();
        }

void CUDA_simulation::project_step_temporal() {

    //calc divergence
    FluidGrid &fluid = env_.fluid_grid;
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;


    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    divergence_kernel<<<blocks, threads>>>(d_u_, 
                                            d_v_, 
                                            d_divergence_, 
                                            width, 
                                            height);
    FLUID_CHECK(cudaGetLastError());

    //tiled solver using temporal blocking (multiple iterations with a bigger tile)

    dim3 tiled_threads(16,16);
    dim3 tiled_blocks((width-2 + tiled_threads.x - 1)/tiled_threads.x,
            (height-2 + tiled_threads.y - 1)/tiled_threads.y);

    //temporal pressure solve does half as many iterations because it does two iterations at once
    //subtract 1 and then perform 2 regular 
    for(std::size_t k = 0; k < (fluid.m_pressure_iter - 1) / 2; k++) {
        pressure_kernel_temporal<<<tiled_blocks, tiled_threads>>>(d_pressure_prev_, 
                                            d_divergence_, 
                                            d_pressure_, 
                                            width,
                                            height);
        FLUID_CHECK(cudaGetLastError());
        pressure_boundaries();
        std::swap(d_pressure_, d_pressure_prev_);
    }

    for (std::size_t k = 0; k < 2; k++) {
        pressure_kernel<<<blocks, threads>>>(
            d_pressure_prev_, d_divergence_, d_pressure_, width, height);
        FLUID_CHECK(cudaGetLastError());
        pressure_boundaries();
        std::swap(d_pressure_, d_pressure_prev_);
    }


    std::swap(d_pressure_, d_pressure_prev_);
    pressure_boundaries();

    project_kernel<<<blocks, threads>>>(d_pressure_, d_u_, d_v_, width, height);
    FLUID_CHECK(cudaGetLastError());


    vel_boundaries();
}

void CUDA_simulation::add_source(std::size_t x, std::size_t y, float size, Vec3 clr) {
    if(size < 0.f) return;
    int first = static_cast<int>(-size);
    int last = static_cast<int>(size);
    std::size_t side = last - first + 1;
    int threads = 256;
    int blocks = (side * side + threads - 1) / threads;
    add_source_kernel<<<blocks, threads>>>(d_density_b_, x, y, size,
                                           clr, env_.m_width, env_.m_height);
    FLUID_CHECK(cudaGetLastError());
}

void CUDA_simulation::diffuse(float dt, const float *source, float *&destination) {
    FluidGrid &fluid = env_.fluid_grid;
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;
    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    const float a = fluid.m_diff_co * dt;
    // Take the source field as the initial guess, just like destination = source.
    FLUID_CHECK(
        cudaMemcpy(destination, source, width * height * sizeof(float), cudaMemcpyDeviceToDevice));
    float *current = destination;
    float *next = d_diffusion_scratch_;
    for(std::size_t iteration = 0; iteration < fluid.m_diffusion_iterations; iteration++) {
        diffuse_kernel<<<blocks, threads>>>(a, source, current, next, width, height);
        FLUID_CHECK(cudaGetLastError());
        scalar_boundaries(next);
        std::swap(current, next);
    }
    if(current != destination) {
        std::swap(destination, d_diffusion_scratch_);
    }
}

void CUDA_simulation::advect_decay(float dt, const float *source, float *dest) {
    FluidGrid &fluid = env_.fluid_grid;
    std::size_t width = env_.m_width;
    std::size_t height = env_.m_height;
    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    advect_decay_kernel<<<blocks, threads>>>(d_u_, d_v_, source, dest, fluid.m_decay, dt, width,
                                             height);
    FLUID_CHECK(cudaGetLastError());
}

void CUDA_simulation::step_fluid(float dt) {
    nvtxRangePushA("fluid_step");
    FluidGrid &fluid = env_.fluid_grid;

    //noise stream if enabled
    
    if (config_.use_noise_stream && config_.noise != NoiseMode::Cpu) {
        FLUID_CHECK(cudaStreamWaitEvent(0, noise_ready_, 0));
    } else {
        fluid.m_elapsed += dt;
        calc_noise(dt);
    }

    calc_vel(dt);

    swap_vel();
    advect_vel(dt);
    vel_boundaries();

    swap_vel();
    diffuse_vel(dt);
    vel_boundaries();

    nvtxRangePushA("pressure_projection");
    FLUID_CHECK(cudaEventRecord(pressure_start_));
    switch (config_.pressure) {
        case PressureMode::Global:
            if (config_.use_graph) {
                project_step_global_graph();
            } else {
                project_step_global();
            }
            break;

        case PressureMode::Tiled:
            project_step_tiled();
            break;

        case PressureMode::Temporal:
            project_step_temporal();
            break;
    }

    FLUID_CHECK(cudaEventRecord(pressure_stop_));
    FLUID_CHECK(cudaEventSynchronize(pressure_stop_));
    float pressure_ms = 0.f;
    FLUID_CHECK(cudaEventElapsedTime(&pressure_ms, pressure_start_, pressure_stop_));
    pressure_gpu_ms_ += pressure_ms;
    ++pressure_samples_;
    nvtxRangePop();

    for(auto &emitter : fluid.m_emitters) {
        add_source(emitter->m_pos.x, emitter->m_pos.y, emitter->m_rad, emitter->m_clr);
    }

    nvtxRangePushA("density_b_diffuse_advect");
    swap_density();

    //diffuse graph implementation
    if (config_.use_graph) {
        if (d_density_b_prev_ != diffusion_graph_source_ ||
            d_density_b_ != diffusion_graph_destination_ ||
            fluid.m_diff_co * dt != diffusion_graph_a_ ||
            fluid.m_diffusion_iterations != 20) {
            throw std::runtime_error("Diffusion graph parameters changed");
        }

        // add_source() was submitted on stream 0.
        FLUID_CHECK(cudaEventRecord(diffusion_ready_, 0));
        FLUID_CHECK(cudaStreamWaitEvent(
            diffusion_stream_, diffusion_ready_, 0));

        FLUID_CHECK(cudaGraphLaunch(diffusion_exec_, diffusion_stream_));

        // Advection on stream 0 must wait for graph output.
        FLUID_CHECK(cudaEventRecord(diffusion_done_, diffusion_stream_));
        FLUID_CHECK(cudaStreamWaitEvent(0, diffusion_done_, 0));
    } else {
        diffuse(dt, d_density_b_prev_, d_density_b_);
    }

    swap_density();
    advect_decay(dt, d_density_b_prev_, d_density_b_);
    scalar_boundaries(d_density_b_);
    nvtxRangePop();

    // Target/particle drift still samples the CPU velocity arrays.
    // The blocking download also reports asynchronous kernel failures.
    nvtxRangePushA("fluid_readback");
    DtH_fluid();
    nvtxRangePop();
#ifdef ENABLE_RENDERER
    fluid.gen_pixels_Rows(0, fluid.m_height);
#endif
    nvtxRangePop();
}
