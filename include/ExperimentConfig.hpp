#pragma once
#include <string>

enum class PressureMode {
    Global,
    Tiled,
    Temporal
};

enum class CompactionMode {
    Atomic,
    PrefixGlobal,
    PrefixShared
};

enum class PlannerMode {
    RepeatedRollout,
    PrecomputedPaths
};

enum class HitMode {
    Bytes,
    Packed,
    Fused
};

enum class NoiseMode {
    Cpu,
    GpuSimplex,
    TensorBasis,
    TensorBasisCuda
};

struct ExperimentConfig {
    PressureMode pressure = PressureMode::Global;
    CompactionMode compaction = CompactionMode::Atomic;
    PlannerMode planner = PlannerMode::PrecomputedPaths;
    HitMode hits = HitMode::Bytes;
    NoiseMode noise = NoiseMode::Cpu;
    bool use_graph = false;
    bool use_noise_stream = false;
    bool use_gpu_waypoints = false;
    bool fuse_diffusion_boundaries = false;
    bool fuse_pressure_boundaries = false;
    bool benchmark_fixed_steps = false;
};

ExperimentConfig loadExperimentConfig(const std::string& path);
