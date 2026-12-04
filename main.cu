#include <iostream>
#include <cuda_runtime.h>
#include <cmath>
#include <ctime>
#include "renderer.h"
#include <chrono>
#include <thread>
#include <string>

#ifdef _WIN32
#include <windows.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#endif

#include "GLFW/glfw3.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "Cuda Runtime Error: " << __FILE__ << ":" << __LINE__ << " -> " \
                      << cudaGetErrorString(err) << std::endl; \
            return 1; \
        } \
    } while (0)

// screen consts
constexpr int W = 854;
constexpr int H = 480;
constexpr float real_width = 12.8f; //in meters
constexpr float real_height = 7.2f;
constexpr float tile_size = real_width/W;

// electrostatic field sources consts
constexpr int particles_count = 10240;
// additional electric sources consts
constexpr int electric_sources_num = 4;
constexpr uint8_t a_electric_src_q = 25;
constexpr int a_electric_x1 = W / 4;
constexpr int a_electric_y1 = H / 4;
constexpr int a_electric_x2 = (3 * W) / 4;
constexpr int a_electric_y2 = (3 * H) / 4;

typedef struct particles {
    float *x, *y,
    *vx, *vy;
    float *q;
} Particles;

typedef struct  electrostaticField {
    float *Ex, *Ey;
} ElectrostaticField;

typedef struct additionalElectricSource {
    float x, y;
    float q;
} AdditionalElectricSource;

__constant__ AdditionalElectricSource d_electric_sources[electric_sources_num];
constexpr int pixels_block_width = 16;
constexpr int pixels_block_height = 16;
constexpr int shared_size = pixels_block_height*pixels_block_width;


__device__ void calculateElectrostaticField(float& Ex, float &Ey, float &V, float rx, float ry, float q) {
    constexpr float plummer_eps = 0.1;
    float r_sq = rx*rx + ry*ry + plummer_eps*plummer_eps;
    float rInv = rsqrtf(r_sq);
    float denominatorInv = rInv * rInv * rInv;
    float q_denInv = q * denominatorInv;
    Ex += q_denInv * rx;
    Ey += q_denInv * ry;
    V += q * rInv; //needed to determine the sign of electrostatic Field in point
}

__global__ void pixelsKernel(Particles particles, ElectrostaticField eField, uchar4* screen) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    float real_pos_x = tile_size * static_cast<float>(x) + tile_size*0.5f;
    float real_pos_y = tile_size * static_cast<float>(y) + tile_size*0.5f;

    float Ex = 0, Ey = 0; //electrostatic field x,y components
    float V = 0; //electric potential

    __shared__ float shared_particles_x[shared_size];
    __shared__ float shared_particles_y[shared_size];
    __shared__ float shared_particles_q[shared_size];

    unsigned int iterations = (particles_count + shared_size-1)/shared_size;
    unsigned int index = blockDim.x*threadIdx.y + threadIdx.x;
    for (int i = 0; i < iterations; i++) {
        unsigned int global_index = i*shared_size + index;
        shared_particles_x[index] = global_index < particles_count ? particles.x[global_index] : 0.0f;
        shared_particles_y[index] = global_index < particles_count ? particles.y[global_index] : 0.0f;
        shared_particles_q[index] = global_index < particles_count ? particles.q[global_index] : 0; /*if global_index >= particles_count,
        an imaginary particle with q = 0 won't affect the field*/
        __syncthreads();
        for (int j = 0; j < shared_size; j++) {
            // electrostatic field from particles
            float rx = real_pos_x - shared_particles_x[j];
            float ry = real_pos_y - shared_particles_y[j];
            float q = shared_particles_q[j];
            calculateElectrostaticField(Ex, Ey, V, rx, ry, q);
        }
        __syncthreads();
    }

    if (x >= W || y >= H) return;

    // electrostatic field from additional electric sources
    for (auto & d_electric_source : d_electric_sources) {
        float rx = real_pos_x - d_electric_source.x;
        float ry = real_pos_y - d_electric_source.y;
        float q = d_electric_source.q;
        calculateElectrostaticField(Ex, Ey, V, rx, ry, q);
    }

    // saving electrostatic field calculations to eField SoA
    unsigned int screen_index = W*y+x;
    eField.Ex[screen_index] = Ex;
    eField.Ey[screen_index] = Ey;

    // pixel's color in rgb
    constexpr float Emax = a_electric_src_q / (tile_size*tile_size); /*Electric field intensity in a point neighbouring
    with additional electric source within a distance of a tile*/
    constexpr float k = 1.0f;
    const float logDenominator = logf(1+k*Emax);

    float E = sqrtf(Ex * Ex + Ey * Ey);
    float saturation = fminf(logf(1 + k*E)/logDenominator, 1.0f);
    auto other = static_cast<uint8_t>(255.0f * (1.0f - saturation));
    uint8_t r = (V > 0.0f) ? 255 : other;
    uint8_t g = other;
    uint8_t b = (V > 0.0f) ? other : 255;

    screen[screen_index] = make_uchar4(r, g, b, 255);
}

constexpr int particles_block_size = 256;
constexpr float multiplier = 0.138f; // The acceleration of two protons standing in a distance of one meter is 0.138 m/s^2
constexpr float dt = 0.0245f; //in seconds
__global__ void particlesKernel(Particles particles, ElectrostaticField eField, uchar4* screen) {
    unsigned int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= particles_count) return;
    float x = particles.x[index];
    float y = particles.y[index];
    float q = particles.q[index];
    int tile_x = min(max(static_cast<int>(x / tile_size), 0), W - 1);
    int tile_y = min(max(static_cast<int>(y / tile_size), 0), H - 1);

    //subtracting particle's own contribution to electrostatic field
    float Ex = eField.Ex[W*tile_y+tile_x];
    float Ey = eField.Ey[W*tile_y+tile_x];
    float tempV = 0.0f;
    float rx = static_cast<float>(tile_x) * tile_size + tile_size*0.5f - x;
    float ry = static_cast<float>(tile_y) * tile_size + tile_size*0.5f - y;
    calculateElectrostaticField(Ex, Ey, tempV, rx, ry, -q);

    float ax = Ex * q * multiplier; //assuming mass = 1u
    float ay = Ey * q * multiplier;
    float vx = particles.vx[index];
    float vy = particles.vy[index];
    constexpr float friction = 0.995f;
    vx = (vx + ax * dt) * friction;
    vy = (vy + ay * dt) * friction;

    // Bouncing from the screen border
    constexpr float eps = 0.01f;
    float dx = vx * dt;
    x = x + dx;
    if (x < 0) {
        x = -x;
        vx = -vx;
    }
    else if (x > real_width) {
        x = 2 * real_width - x;
        vx = -vx;
    }
    x = fminf(fmaxf(x, 0.0f), real_width - eps);

    float dy = vy * dt;
    y = y + dy;
    if (y < 0) {
        y = -y;
        vy = -vy;
    }
    else if (y > real_height) {
        y = 2 * real_height - y;
        vy = -vy;
    }
    y = fminf(fmaxf(y, 0.0f), real_height - eps);

    particles.x[index] = x;
    particles.y[index] = y;
    particles.vx[index] = vx;
    particles.vy[index] = vy;

    // particles' pixels
    int px = static_cast<int>(x / tile_size);
    int py = static_cast<int>(y / tile_size);

    uchar4 rgb;
    if (q < 0)
        rgb = make_uchar4(0, 0, 255, 255);
    else
        rgb = make_uchar4(255, 0, 0, 255);

    // screen[idx] = rgb;

    for (int oy = -1; oy <= 0; ++oy) {
        int ny = py + oy;
        if (ny < 0 || ny >= H) continue;

        for (int ox = -1; ox <= 0; ++ox) {
            int nx = px + ox;
            if (nx < 0 || nx >= W) continue;

            int idx = W * ny + nx;
            screen[idx] = rgb;
        }
    }

}

void initialiseAndRandomizeHostParticles(Particles* h_p);
void initialiseAdditionalElectricSources(AdditionalElectricSource* h_electric_sources);
void freeHostParticles(const Particles* h_p);

#include "cpu_comparison.h"

int main() {
    // Additional electric sources
    AdditionalElectricSource h_electric_sources[electric_sources_num];
    initialiseAdditionalElectricSources(h_electric_sources);

    //randomising particles on the host
    Particles h_particles;
    initialiseAndRandomizeHostParticles(&h_particles);

    Particles d_particles;
    ElectrostaticField d_electrostatic_field;
    uchar4* d_screen;

    CUDA_CHECK(cudaMalloc(&d_particles.q, particles_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_particles.x, particles_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_particles.y, particles_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_particles.vx, particles_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_particles.vy, particles_count * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_electrostatic_field.Ex, W*H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_electrostatic_field.Ey, W*H * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_particles.q, h_particles.q, particles_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particles.x, h_particles.x, particles_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particles.y, h_particles.y, particles_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particles.vx, h_particles.vx, particles_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particles.vy, h_particles.vy, particles_count * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpyToSymbol(d_electric_sources, h_electric_sources, sizeof(h_electric_sources)));

    // Uncomment to perform GPU kernels and corresponding CPU functions comparison
    // int val = cpu_comparison::Compare();
    // if (val != cudaSuccess) return val;

    dim3 pixels_block(pixels_block_width, pixels_block_height);
    dim3 pixels_grid((W + pixels_block.x - 1) / pixels_block.x,
                 (H + pixels_block.y - 1) / pixels_block.y);
    dim3 particles_block(particles_block_size);
    dim3 particles_grid((particles_count + particles_block_size - 1) / particles_block_size);

    Renderer renderer(1280, 720, W, H, "Electrostatic Field CUDA");
    const auto target_time = std::chrono::duration<double>(dt);
    auto fpsTimer = std::chrono::steady_clock::now();
    int frameCount = 0;

#ifdef _WIN32
    timeBeginPeriod(1); // sets time precision of std::this_thread::sleep_for to 1 ms
#endif

    bool isPaused = false;
    bool spaceWasPressed = false;
    while (!renderer.shouldClose()) {
        bool spacePressed = renderer.isKeyPressed(GLFW_KEY_SPACE);
        if (spacePressed && !spaceWasPressed) {
            isPaused = !isPaused;
        }
        spaceWasPressed = spacePressed;
        std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
        d_screen = renderer.mapBuffer();

        if (!isPaused)
        {
            pixelsKernel<<<pixels_grid, pixels_block>>>(d_particles, d_electrostatic_field, d_screen);
            particlesKernel<<<particles_grid, particles_block>>>(d_particles, d_electrostatic_field, d_screen);
            CUDA_CHECK(cudaGetLastError());
        }
        renderer.unmapAndDraw();

        // rendering FPS counter on screen
        frameCount++;
        auto now = std::chrono::steady_clock::now();
        auto fpsElapsed = std::chrono::duration<double>(now - fpsTimer).count();
        if (fpsElapsed > 0.5) {
            double fps = frameCount/fpsElapsed;
            std::string title = "Electrostatic Field CUDA | FPS: " + std::to_string(static_cast<int>(fps));
            renderer.setTitle(title.c_str());
            frameCount = 0;
            fpsTimer = std::chrono::steady_clock::now();
        }

        // sleeping so that the loop lasts dt
        auto elapsed = std::chrono::steady_clock::now() - begin;
        auto sleep_margin = std::chrono::duration<double>(0.002);
        if (elapsed < target_time - sleep_margin) {
            std::this_thread::sleep_for(target_time - sleep_margin - elapsed);
        }
        while (std::chrono::steady_clock::now() - begin < target_time){}
    }

#ifdef _WIN32
    timeEndPeriod(1);
#endif

    // freeing up memory
    CUDA_CHECK(cudaFree(d_particles.q));
    CUDA_CHECK(cudaFree(d_particles.x));
    CUDA_CHECK(cudaFree(d_particles.y));
    CUDA_CHECK(cudaFree(d_particles.vx));
    CUDA_CHECK(cudaFree(d_particles.vy));
    CUDA_CHECK(cudaFree(d_electrostatic_field.Ex));
    CUDA_CHECK(cudaFree(d_electrostatic_field.Ey));
    freeHostParticles(&h_particles);
    return 0;
}

void initialiseAdditionalElectricSources(AdditionalElectricSource* h_electric_sources) {
    h_electric_sources[0].x = a_electric_x1*tile_size + 0.5f * tile_size;
    h_electric_sources[0].y = a_electric_y1*tile_size + 0.5f * tile_size;
    h_electric_sources[0].q = a_electric_src_q;

    h_electric_sources[1].x = a_electric_x1*tile_size + 0.5f * tile_size;
    h_electric_sources[1].y = a_electric_y2*tile_size + 0.5f * tile_size;
    h_electric_sources[1].q = -a_electric_src_q;

    h_electric_sources[2].x = a_electric_x2*tile_size + 0.5f * tile_size;
    h_electric_sources[2].y = a_electric_y2*tile_size + 0.5f * tile_size;
    h_electric_sources[2].q = a_electric_src_q;

    h_electric_sources[3].x = a_electric_x2*tile_size + 0.5f * tile_size;
    h_electric_sources[3].y = a_electric_y1*tile_size + 0.5f * tile_size;
    h_electric_sources[3].q = -a_electric_src_q;
}

void initialiseAndRandomizeHostParticles(Particles* h_p) {
    h_p->x = new float[particles_count];
    h_p->y = new float[particles_count];
    h_p->vx = new float[particles_count];
    h_p->vy = new float[particles_count];
    h_p->q = new float[particles_count];
    srand(static_cast<unsigned int>(time(nullptr)));
    for (int i = 0; i < particles_count; i++) {
        h_p->q[i] = i%2 == 0 ? -1.0f : 1.0f;
        h_p->x[i] = static_cast<float>(rand()%100)/100.0f * real_width;
        h_p->y[i] = static_cast<float>(rand()%100)/100.0f * real_height;
        h_p->vx[i] = i%2 == 0 ? 5.0f : -5.0f;
        h_p->vy[i] = i%2 == 0 ? 5.0f : -5.0f;
    }
}

void freeHostParticles(const Particles* h_p) {
    delete[] h_p->x;
    delete[] h_p->y;
    delete[] h_p->vx;
    delete[] h_p->vy;
    delete[] h_p->q;
}