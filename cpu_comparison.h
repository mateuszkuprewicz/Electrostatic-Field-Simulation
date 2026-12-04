#pragma once
#include <cmath>
#include <vector_types.h>

namespace cpu_comparison
{
    inline void calculateElectrostaticFieldCPU(float& Ex, float& Ey, float& V, float rx, float ry, float q) {
        constexpr float distance_eps = 0.1f;
        float r_sq = rx * rx + ry * ry + distance_eps * distance_eps;
        float rInv = 1.0f / std::sqrt(r_sq);
        float denominatorInv = rInv * rInv * rInv;
        float q_denInv = q * denominatorInv;
        Ex += q_denInv * rx;
        Ey += q_denInv * ry;
        V += q * rInv;
    }

    inline void pixelsCPU(Particles particles, const AdditionalElectricSource* sources, ElectrostaticField eField, uchar4* screen) {
        constexpr float Emax = a_electric_src_q / (tile_size * tile_size);
        constexpr float k = 1.0f;
        const float logDenominator = std::log(1.0f + k * Emax);

        for (int y = 0; y < H; ++y) {
            float real_pos_y = tile_size * static_cast<float>(y) + tile_size * 0.5f;
            for (int x = 0; x < W; ++x) {
                float real_pos_x = tile_size * static_cast<float>(x) + tile_size * 0.5f;

                float Ex = 0.0f, Ey = 0.0f, V = 0.0f;

                for (int i = 0; i < particles_count; ++i) {
                    float rx = real_pos_x - particles.x[i];
                    float ry = real_pos_y - particles.y[i];
                    calculateElectrostaticFieldCPU(Ex, Ey, V, rx, ry, particles.q[i]);
                }

                for (int i = 0; i < electric_sources_num; ++i) {
                    float rx = real_pos_x - sources[i].x;
                    float ry = real_pos_y - sources[i].y;
                    calculateElectrostaticFieldCPU(Ex, Ey, V, rx, ry, sources[i].q);
                }

                int screen_index = W * y + x;
                eField.Ex[screen_index] = Ex;
                eField.Ey[screen_index] = Ey;

                float E = std::sqrt(Ex * Ex + Ey * Ey);
                float saturation = std::min(std::log(1.0f + k * E) / logDenominator, 1.0f);
                auto other = static_cast<uint8_t>(255.0f * (1.0f - saturation));
                uint8_t r = (V > 0.0f) ? 255 : other;
                uint8_t g = other;
                uint8_t b = (V > 0.0f) ? other : 255;

                screen[screen_index] = make_uchar4(r, g, b, 255);
            }
        }
    }

    inline void particlesCPU(Particles particles, ElectrostaticField eField, uchar4* screen) {
        constexpr float friction = 0.995f;
        constexpr float eps = 0.01f;

        for (int index = 0; index < particles_count; ++index) {
            float x = particles.x[index];
            float y = particles.y[index];
            float q = particles.q[index];

            int tile_x = std::min(std::max(static_cast<int>(x / tile_size), 0), W - 1);
            int tile_y = std::min(std::max(static_cast<int>(y / tile_size), 0), H - 1);

            float Ex = eField.Ex[W * tile_y + tile_x];
            float Ey = eField.Ey[W * tile_y + tile_x];
            float tempV = 0.0f;
            float rx = static_cast<float>(tile_x) * tile_size + tile_size * 0.5f - x;
            float ry = static_cast<float>(tile_y) * tile_size + tile_size * 0.5f - y;
            calculateElectrostaticFieldCPU(Ex, Ey, tempV, rx, ry, -q);

            float ax = Ex * q * multiplier;
            float ay = Ey * q * multiplier;
            float vx = (particles.vx[index] + ax * dt) * friction;
            float vy = (particles.vy[index] + ay * dt) * friction;

            x += vx * dt;
            if (x < 0.0f) {
                x = -x;
                vx = -vx;
            } else if (x > real_width) {
                x = 2.0f * real_width - x;
                vx = -vx;
            }
            x = std::min(std::max(x, 0.0f), real_width - eps);

            y += vy * dt;
            if (y < 0.0f) {
                y = -y;
                vy = -vy;
            } else if (y > real_height) {
                y = 2.0f * real_height - y;
                vy = -vy;
            }
            y = std::min(std::max(y, 0.0f), real_height - eps);

            particles.x[index] = x;
            particles.y[index] = y;
            particles.vx[index] = vx;
            particles.vy[index] = vy;

            int px = static_cast<int>(x / tile_size);
            int py = static_cast<int>(y / tile_size);
            uchar4 rgb = (q < 0.0f) ? make_uchar4(0, 0, 255, 255) : make_uchar4(255, 0, 0, 255);

            for (int oy = -1; oy <= 0; ++oy) {
                int ny = py + oy;
                if (ny < 0 || ny >= H) continue;
                for (int ox = -1; ox <= 0; ++ox) {
                    int nx = px + ox;
                    if (nx < 0 || nx >= W) continue;
                    screen[W * ny + nx] = rgb;
                }
            }
        }
    }

    inline int Compare() {
        dim3 pixels_block(pixels_block_width, pixels_block_height);
        dim3 pixels_grid((W + pixels_block.x - 1) / pixels_block.x,
                         (H + pixels_block.y - 1) / pixels_block.y);
        dim3 particles_block(particles_block_size);
        dim3 particles_grid((particles_count + particles_block_size - 1) / particles_block_size);

        // Cpu data initialisation
        AdditionalElectricSource h_sources_bench[electric_sources_num];
        initialiseAdditionalElectricSources(h_sources_bench);

        Particles h_particles_bench;
        initialiseAndRandomizeHostParticles(&h_particles_bench);

        ElectrostaticField h_eField_bench{new float[W * H], new float[W * H]};
        auto* h_screen_bench = new uchar4[W * H];

        // GPU data initialisation
        Particles d_particles_bench;
        ElectrostaticField d_eField_bench;
        uchar4* d_screen_bench = nullptr;

        CUDA_CHECK(cudaMalloc(&d_particles_bench.q, particles_count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_particles_bench.x, particles_count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_particles_bench.y, particles_count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_particles_bench.vx, particles_count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_particles_bench.vy, particles_count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_eField_bench.Ex, W * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_eField_bench.Ey, W * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_screen_bench, W * H * sizeof(uchar4)));

        CUDA_CHECK(cudaMemcpy(d_particles_bench.q, h_particles_bench.q, particles_count * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_particles_bench.x, h_particles_bench.x, particles_count * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_particles_bench.y, h_particles_bench.y, particles_count * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_particles_bench.vx, h_particles_bench.vx, particles_count * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_particles_bench.vy, h_particles_bench.vy, particles_count * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyToSymbol(d_electric_sources, h_sources_bench, sizeof(h_sources_bench)));

        std::cout << "=== Comparison ===" << std::endl;

        // GPU: pixelsKernel
        auto t0 = std::chrono::steady_clock::now();
        pixelsKernel<<<pixels_grid, pixels_block>>>(d_particles_bench, d_eField_bench, d_screen_bench);
        CUDA_CHECK(cudaDeviceSynchronize());
        double gpu_px = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "GPU pixelsKernel:    " << gpu_px << " ms" << std::endl;

        // GPU: particlesKernel
        auto t1 = std::chrono::steady_clock::now();
        particlesKernel<<<particles_grid, particles_block>>>(d_particles_bench, d_eField_bench, d_screen_bench);
        CUDA_CHECK(cudaDeviceSynchronize());
        double gpu_pt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        std::cout << "GPU particlesKernel: " << gpu_pt << " ms" << std::endl;

        // CPU: pixelsCPU
        auto t2 = std::chrono::steady_clock::now();
        pixelsCPU(h_particles_bench, h_sources_bench, h_eField_bench, h_screen_bench);
        double cpu_px = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
        std::cout << "CPU pixelsCPU:       " << cpu_px << " ms (Speedup: " << (cpu_px / gpu_px) << "x)" << std::endl;

        // CPU: particlesCPU
        auto t3 = std::chrono::steady_clock::now();
        particlesCPU(h_particles_bench, h_eField_bench, h_screen_bench);
        double cpu_pt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
        std::cout << "CPU particlesCPU:    " << cpu_pt << " ms (Speedup: " << (cpu_pt / gpu_pt) << "x)" << std::endl;

        std::cout << "TOTAL GPU: " << (gpu_px + gpu_pt) << " ms | TOTAL CPU: " << (cpu_px + cpu_pt)
                  << " ms | Speedup: " << ((cpu_px + cpu_pt) / (gpu_px + gpu_pt)) << "x" << std::endl;
        std::cout << "==========================" << std::endl;

        CUDA_CHECK(cudaFree(d_particles_bench.q));
        CUDA_CHECK(cudaFree(d_particles_bench.x));
        CUDA_CHECK(cudaFree(d_particles_bench.y));
        CUDA_CHECK(cudaFree(d_particles_bench.vx));
        CUDA_CHECK(cudaFree(d_particles_bench.vy));
        CUDA_CHECK(cudaFree(d_eField_bench.Ex));
        CUDA_CHECK(cudaFree(d_eField_bench.Ey));
        CUDA_CHECK(cudaFree(d_screen_bench));

        freeHostParticles(&h_particles_bench);
        delete[] h_eField_bench.Ex;
        delete[] h_eField_bench.Ey;
        delete[] h_screen_bench;

        return cudaSuccess;
    }
}

