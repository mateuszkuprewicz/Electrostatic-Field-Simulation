cmake_minimum_required(VERSION 3.28)
project(Cuda LANGUAGES C CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CUDA_STANDARD 20)

# Portable GPU architectures (Turing, Ampere, Ada + PTX for newer GPUs like Blackwell)
set(CMAKE_CUDA_ARCHITECTURES "75;86;89")

# Optional: embed MSVC runtime on Windows so users don't need VC++ Redistributable
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

find_package(OpenGL REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_subdirectory(external/glfw)

add_library(glad STATIC external/glad/src/glad.c)
target_include_directories(glad PUBLIC external/glad/include)

add_executable(Cuda main.cu renderer.cpp
        cpu_comparison.h
)

set_target_properties(Cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
)

target_link_libraries(Cuda PRIVATE
        OpenGL::GL
        glfw
        glad
        CUDA::cudart_static
)

target_compile_options(Cuda PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wall;-Wextra;-Wconversion>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>

        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3;--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:GNU,Clang>>:-Xcompiler=-Wall,-Wextra,-Wconversion>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>

        $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--display_error_number>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_warning=integer_sign_change>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_warning=set_but_not_used>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_warning=declared_but_not_referenced>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-warn-double-usage>
)