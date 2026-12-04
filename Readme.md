# Electrostatic Field Simulation (CUDA + OpenGL)
### [Runs on Linux and Windows]

https://github.com/user-attachments/assets/6f7c1d67-0883-47bc-93d7-a2077b123fb2

A real-time 2D simulation of electrostatic interactions between electrons, protons, and four stationary field sources. Developed from scratch, the simulation computes interactions in parallel on the GPU using CUDA and visualizes them with OpenGL.

## Controls
* **Space** – pause / resume the simulation

## Build & Run

### Pre-compiled Binary (Windows)
A ready-to-run `.exe` is available in the **Releases** section of this repository. It requires an NVIDIA GPU with up-to-date drivers (CUDA Toolkit is not required to run the release binary).

### Building from Source
**Prerequisites:**
- NVIDIA GPU with CUDA support
- CUDA Toolkit
- CMake 3.28+
- C++20-compatible compiler (GCC/Clang on Linux, MSVC on Windows)

**Build commands:**
```bash
git clone https://github.com/mateuszkuprewicz/Electrostatic-Field-Simulation.git
cd Electrostatic-Field-Simulation
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```
Run the created `build/Release/Cuda.exe` [windows] or `build/Cuda` [Linux] 

## File Structure
* **`main.cu`** – data initialization, the main simulation loop, and two CUDA kernels:
    * `pixelsKernel` – calculates the electrostatic field components ($E_x, E_y$) and potential ($V$) for each pixel (using Plummer softening method which replaces distance r with $\sqrt{r^2 + eps^2}$), uses `__shared__` memory for particles and `__constant__` memory for static sources, then writes the background color to the image buffer.
    * `particlesKernel` – subtracts each particle's own contribution from the field, updates its velocity (with `friction`) and position, reflecting it off the screen edges, and draws the particle in the image buffer.
* **`renderer.h` / `renderer.cpp`** – window handling (GLFW), CUDA–OpenGL image buffer mapping (interop), and FPS display.
* **`cpu_comparison.h`** - CPU implementations of the tasks performed by the kernels and timing comparisons:
  * `pixelsCPU` - calculates the electrostatic field components (corresponds to `pixelsKernel`)
  * `particlesCPU` - calculates particle velocity and position (corresponds to `particlesKernel`)
  * `Compare` - compares the execution times of the kernels and their corresponding functions. The function call is commented out in main() in `main.cu` because the CPU takes a very long time to finish. To run the comparison, simply uncomment it.
* **`CMakeLists.txt`** – CMake build configuration (CUDA + OpenGL).
* **`external/`** – external libraries (glfw, glad).

## Performance (GPU vs. CPU)
Single simulation step benchmark (`854x480` resolution, `10,240` particles):  
Run on NVIDIA GeForce RTX 3050 Laptop GPU

| Stage                                                     | GPU (CUDA) | CPU (single-threaded) | Speedup |
|:----------------------------------------------------------| :---: | :---: | :---: |
| **Field & Pixels** (`pixelsKernel` / `pixelsCPU`)         | 26.0643 ms | 58628.9 ms | **2249.4x** |
| **Particle Physics** (`particlesKernel` / `particlesCPU`) | 0.144 ms | 0.9768 ms | **6.78x** |
| **Total**                                                 | **26.2083 ms** | **58629.9 ms** | **2237.07x** |

## Fun Observations
* The starting speed of particles doesn't have any impact on the final position the particles converge to; because of friction, the model converges to the state of the lowest potential energy. 
* However even with the friction (which dissipates kinetic energy out of the model), none of the particles come to a complete stop, even after a long time (e.g., 10 minutes). One of the reasons may be numerical errors caused by discretizing space and time:
  * When a particle is too near to a static electric source of the opposite sign, the generated force is so big, the speed of the particle is enough for the particle to completely overshoot the region affected by the source's electrostatic field. Then the particle instead of circling around electric source gets knocked out of orbit. This effect may be reduced by artificially slowing down particles: either increasing the friction, or increasing the Plummer softening eps.
* When Plummer softening eps is increased too much (e.g. to 0.25), the electrostatic field becomes neutral after a few seconds and the particles stop move but vibrate, which is an expected end state of the field. Additionaly the numerical error from space and time discretization mentioned above doesn't have much impact. However, then during the simulation the particles move unnaturally. 
