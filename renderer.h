#pragma once
#include <cuda_runtime.h>

struct GLFWwindow;
struct cudaGraphicsResource;

class Renderer {
public:
    Renderer(int winW, int winH, int simW, int simH, const char* title);
    ~Renderer();

    bool shouldClose() const;
    uchar4* mapBuffer();   // borrows PBO to CUDA
    void unmapAndDraw();   // returns PBO to OpenGL and draws a frame
    void setTitle(const char* title);
    bool isKeyPressed(int key) const;

private:
    int simW_, simH_;
    GLFWwindow* window_ = nullptr;
    unsigned int pbo_ = 0;
    unsigned int tex_ = 0;
    unsigned int vao_ = 0;
    unsigned int shaderProgram_ = 0;
    cudaGraphicsResource* cudaPboResource_ = nullptr;
};