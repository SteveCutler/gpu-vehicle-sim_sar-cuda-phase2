#include "ExperimentConfig.hpp"

#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {

std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");

    if (first == std::string::npos) {
        return "";
    }

    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

} // namespace

ExperimentConfig loadExperimentConfig(const std::string& path) {
    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error("Cannot open config file: " + path);
    }

    ExperimentConfig config;
    std::unordered_set<std::string> seen_keys;
    std::string line;
    std::size_t line_number = 0;

    while (std::getline(file, line)) {
        ++line_number;

        const auto comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }

        line = trim(line);
        if (line.empty()) {
            continue;
        }

        const auto equals = line.find('=');
        if (equals == std::string::npos) {
            throw std::runtime_error(
                "Expected key=value on line " + std::to_string(line_number)
            );
        }

        const std::string key = trim(line.substr(0, equals));
        const std::string value = trim(line.substr(equals + 1));

        if (!seen_keys.insert(key).second) {
            throw std::runtime_error("Duplicate config key: " + key);
        }

        if (key == "pressure") {
            if (value == "global") {
                config.pressure = PressureMode::Global;
            } else if (value == "tiled") {
                config.pressure = PressureMode::Tiled;
            } else if (value == "temporal") {
                config.pressure = PressureMode::Temporal;
            } else {
                throw std::runtime_error("Unknown pressure mode: " + value);
            }

        } else if (key == "compaction") {
            if (value == "atomic") {
                config.compaction = CompactionMode::Atomic;
            } else if (value == "prefix_global" || value == "prefix_scan") {
                config.compaction = CompactionMode::PrefixGlobal;
            } else if (value == "prefix_shared") {
                config.compaction = CompactionMode::PrefixShared;
            } else {
                throw std::runtime_error("Unknown compaction mode: " + value);
            }

        } else if (key == "planner") {
            if (value == "repeated") {
                config.planner = PlannerMode::RepeatedRollout;
            } else if (value == "precomputed") {
                config.planner = PlannerMode::PrecomputedPaths;
            } else {
                throw std::runtime_error("Unknown planner mode: " + value);
            }

        } else if (key == "use_graph") {
            if (value == "true") {
                config.use_graph = true;
            } else if (value == "false") {
                config.use_graph = false;
            } else {
                throw std::runtime_error("use_graph must be true or false");
            }

        }
         else if (key == "use_noise_stream") {
            if (value == "true") {
                config.use_noise_stream = true;
            } else if (value == "false") {
                config.use_noise_stream = false;
            } else {
                throw std::runtime_error("use_noise_stream must be true or false");
            }
        }
        else if (key == "use_gpu_waypoints") {
            if (value == "true") {
                config.use_gpu_waypoints = true;
            } else if (value == "false") {
                config.use_gpu_waypoints = false;
            } else {
                throw std::runtime_error("use_gpu_waypoints must be true or false");
            }
        }
        else if (key == "fuse_diffusion_boundaries") {
            if (value == "true") {
                config.fuse_diffusion_boundaries = true;
            } else if (value == "false") {
                config.fuse_diffusion_boundaries = false;
            } else {
                throw std::runtime_error("fuse_diffusion_boundaries must be true or false");
            }
        }
        else if (key == "fuse_pressure_boundaries") {
            if (value == "true") {
                config.fuse_pressure_boundaries = true;
            } else if (value == "false") {
                config.fuse_pressure_boundaries = false;
            } else {
                throw std::runtime_error("fuse_pressure_boundaries must be true or false");
            }
        }
        else if (key == "benchmark_fixed_steps") {
            if (value == "true") {
                config.benchmark_fixed_steps = true;
            } else if (value == "false") {
                config.benchmark_fixed_steps = false;
            } else {
                throw std::runtime_error("benchmark_fixed_steps must be true or false");
            }
        }
            else if (key == "hits") {
            if (value == "bytes") {
                config.hits = HitMode::Bytes;
            } else if (value == "packed") {
                config.hits = HitMode::Packed;
            } else if (value == "fused") {
                config.hits = HitMode::Fused;
            } else {
                throw std::runtime_error("Unknown hits mode: " + value);
            }
        } else if (key == "noise") {
            if (value == "cpu") {
                config.noise = NoiseMode::Cpu;
            } else if (value == "gpu_simplex") {
                config.noise = NoiseMode::GpuSimplex;
            } else if (value == "tensor_basis") {
                config.noise = NoiseMode::TensorBasis;
            } else if (value == "tensor_basis_cuda") {
                config.noise = NoiseMode::TensorBasisCuda;
            } else {
                throw std::runtime_error("Unknown noise mode: " + value);
            }
        } else {
            throw std::runtime_error("Unknown config key: " + key);
        }
    }

    return config;
}
