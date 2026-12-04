#pragma once
#include <cstddef>
#include <cuda_runtime.h>
#include "vehicle/vehicleBatch.hpp"
#include "vehicle/environment.hpp"
#include "vehicle/ProbabilityMap.hpp"
#include "vehicle/controller.hpp"
#include "vehicle/dynamics.hpp"
#include "vehicle/vehicleTypes.hpp"
#include "vehicle/SearchPlanner.hpp"
#include "vehicle/DriftItem.hpp"
#include <cuda_fp16.h>  
#include "ExperimentConfig.hpp"


class CUDA_simulation
{
public:
    CUDA_simulation(SearchPlanner& planner,
        DriftItem& target, 
        ProbabilityMap& p_map,
        ProbabilityMap& temp_map,
        environment& env,
        std::size_t N,
        float dt,
        std::size_t cell_size):
        planner_(planner),
        target_(target),
        p_map_(p_map),
        temp_map_(temp_map),
        env_(env),
        v_count_(N),
        dt_(dt),
        cell_size_(cell_size)
        {};
    
    CUDA_simulation(const CUDA_simulation&) = delete;
    CUDA_simulation& operator=(const CUDA_simulation&) = delete;

    ~CUDA_simulation();

    std::size_t runCudaSimulation(vehicleBatch& vehicles, std::size_t steps);
    double pressure_gpu_ms() const { return pressure_gpu_ms_; }
    std::size_t pressure_samples() const { return pressure_samples_; }
    void init_simulation(vehicleBatch& vehicles);
    void HtD_vehicles(const vehicleBatch& vehicles);
    void DtH_vehicles(vehicleBatch& vehicles);

    void step_vehicles();

    void calc_p_horizon(std::size_t steps);
    void particle_scan();
    void find_waypoints();
    void calc_occ_maps(std::size_t steps, std::size_t p_count);
    void calc_paths(vehicleBatch& vehicles, std::size_t steps, std::size_t p_count);
    void path_hits();
    void path_hits_repeated(vehicleBatch& vehicles);
    void score_paths(vehicleBatch& vehicles);
    std::pair<float,float> convert_cell(std::size_t cell);
    void update_particles();
    void particle_cull_atomic();
    void particle_cull_prefix();
    void particle_cull_prefix_smem();
    void compute_prob_cuda();
    void path_hits_packed();
    void score_paths_packed(vehicleBatch& vehicles);
    void hit_score_fused(vehicleBatch& vehicles);

    void step_fluid(float dt);
    void HtD_fluid();
    void DtH_fluid();
    void DtH_fluid_export();
    void calc_noise(float dt, cudaStream_t stream = 0);
    cudaStream_t noise_stream_ = nullptr;
    cudaEvent_t noise_ready_ = nullptr;
    
    void calc_vel(float dt);
    void advect_vel(float dt);
    void diffuse_vel(float dt);
    void swap_vel();
    void swap_density();
    void vel_boundaries();
    void pressure_boundaries();
    void scalar_boundaries(float* field, cudaStream_t stream = 0);
 
    void project_step_global();
    void project_step_tiled();
    void project_step_temporal();
    void add_source(std::size_t x, std::size_t y, float size, Vec3 clr);
    void diffuse(float dt, const float* source, float*& destination);
    void advect_decay(float dt, const float* source, float* dest);

    //diffusion graph setup
    void init_diffusion_graph();

    cudaStream_t diffusion_stream_ = nullptr;
    cudaEvent_t diffusion_ready_ = nullptr;
    cudaEvent_t diffusion_done_ = nullptr;
    cudaGraphExec_t diffusion_exec_ = nullptr;

    const float* diffusion_graph_source_ = nullptr;
    float* diffusion_graph_destination_ = nullptr;
    float diffusion_graph_a_ = 0.f;

    //pressure graph setup

    void init_pressure_graphs();
    void project_step_global_graph();

    cudaStream_t pressure_stream_ = nullptr;
    cudaEvent_t pressure_ready_ = nullptr;
    cudaEvent_t pressure_done_ = nullptr;
    cudaGraphExec_t pressure_exec_[2] = {nullptr, nullptr};

    float* pressure_graph_write_[2] = {nullptr, nullptr};
    float* pressure_graph_read_[2] = {nullptr, nullptr};

    //experiment config
    void setConfig(const ExperimentConfig& config) {
    config_ = config;
}
  

    //init objects
    Controller controller;
    Dynamics dynamics;
    VehicleState vs{};
    Action action{};
    VehicleState newState{};
    SearchPlanner& planner_;
    DriftItem& target_;
    ProbabilityMap& p_map_;
    ProbabilityMap& temp_map_;
    environment& env_;


private:
    cudaEvent_t pressure_start_ = nullptr;
    cudaEvent_t pressure_stop_ = nullptr;
    double pressure_gpu_ms_ = 0.0;
    std::size_t pressure_samples_ = 0;



    //VEHICLE POINTER VARS
    float* vs_x = nullptr;
    float* vs_y = nullptr;
    float* vs_vx = nullptr;
    float* vs_vy = nullptr;
    float* vs_heading = nullptr;
    float* vs_turnRate = nullptr;
    float* vs_goalx = nullptr;
    float* vs_goaly = nullptr;
    float sensor_radius_ = 0;
    
    //FLUID POINTER VARS
    // Noise used to generate the velocity disturbance
    float* d_noise_ = nullptr;
    // Tensor-basis mode reuses these allocations for every fluid step.
    __half* d_noise_basis_x_ = nullptr;
    __half* d_noise_basis_y_ = nullptr;
    float* d_noise_tensor_padded_ = nullptr;
    std::size_t noise_padded_width_ = 0;
    std::size_t noise_padded_height_ = 0;
    float elapsed_dt = 0.f;
    
    // density
    float* d_density_r_ = nullptr;
    float* d_density_g_ = nullptr;
    float* d_density_b_ = nullptr;
    float* d_density_r_prev_ = nullptr;
    float* d_density_g_prev_ = nullptr;
    float* d_density_b_prev_ = nullptr;
    
    // Projection
    float* d_divergence_ = nullptr;
    float* d_pressure_ = nullptr;
    float* d_pressure_prev_ = nullptr;
    float* d_diffusion_scratch_ = nullptr;
    
    float* d_u_ = nullptr;
    float* d_v_ = nullptr;
    float* d_u_prev_ = nullptr;
    float* d_v_prev_ = nullptr;
    
    //WAYPOINT DEVICES
    float* d_waypoints_x = nullptr;
    float* d_waypoints_y = nullptr;
    float* d_waypoint_pairs_ = nullptr;
    float* d_vehicle_paths_x = nullptr;
    float* d_vehicle_paths_y = nullptr;
    unsigned int* d_occupancy_map = nullptr;
    unsigned int* d_occupancy_maps_ = nullptr;
    std::vector<unsigned int> occupancy_maps_;
    std::size_t candidate_waypoints_ = 3;
    unsigned int* d_best_wp = nullptr;
    unsigned int* d_path_scores = nullptr;
    std::vector<unsigned int> path_scores;

    //PARTICLE POINTER VARS
    PredictionParticle* d_particles_ = nullptr;
    PredictionParticle* d_particle_buffer_ = nullptr;
    unsigned int* d_remainder = nullptr;
    unsigned char* d_remove_particles_ = nullptr;
    unsigned int* d_dead_prefix = nullptr;
    PredictionParticle* d_p_horizons = nullptr;
    std::vector<PredictionParticle> horizons_;
    unsigned char* d_hit_map = nullptr;
    unsigned int* d_local_totals = nullptr;
    unsigned int* d_packed_hits = nullptr;

    std::size_t cell_count_;
    std::size_t v_count_;
    float dt_;
    std::size_t cell_size_;

    //config
    ExperimentConfig config_;

};
