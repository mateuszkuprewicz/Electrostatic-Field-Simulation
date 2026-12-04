#include "renderer.h"
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <iostream>
#include <stdexcept>
#include <string>

void cudaCheck(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA Interop Error(") + context + std::string("): ") + cudaGetErrorString(err)
            );
    }
}

void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    glViewport(0, 0, width, height);
}

const char* vertexShaderSource = R"(
#version 330 core
out vec2 TexCoords;

void main() {
    const vec2 positions[3] = vec2[](
        vec2(-1.0, -1.0),
        vec2(3.0, -1.0),
        vec2(-1.0, 3.0)
    );
    const vec2 uvs[3] = vec2[](
        vec2(0.0, 0.0),
        vec2(2.0, 0.0),
        vec2(0.0, 2.0)
    );
    TexCoords = uvs[gl_VertexID];
    gl_Position = vec4(positions[gl_VertexID], 0.0, 1.0);
}
)";

const char* fragmentShaderSource = R"(
#version 330 core
in vec2 TexCoords;
out vec4 FragColor;

uniform sampler2D screenTexture;
void main() {
    FragColor = texture(screenTexture, TexCoords);
}
)";

Renderer::Renderer(int winW, int winH, int simW, int simH, const char *title)
    : simW_(simW), simH_(simH)
{
    if (!glfwInit()) {
        throw std::runtime_error("Could not initialize GLFW.");
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    // creating window
    window_ = glfwCreateWindow(winW, winH, title, nullptr, nullptr);
    if (!window_) {
        glfwTerminate();
        throw std::runtime_error("Could not create GLFW window.");
    }

    glfwMakeContextCurrent(window_);
    //glfwSwapInterval(1); // V-Sync

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        glfwDestroyWindow(window_);
        glfwTerminate();
        throw std::runtime_error("Could not initialize GLAD.");
    }
    std::cout << "OpenGL Renderer: " << glGetString(GL_RENDERER) << std::endl;

    glViewport(0, 0, winW, winH);
    glfwSetFramebufferSizeCallback(window_, framebuffer_size_callback);

    // creating shaders
    unsigned int vertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertexShader, 1, &vertexShaderSource, nullptr);
    glCompileShader(vertexShader);
    int success = 0;
    char infoLog[512];
    glGetShaderiv(vertexShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(vertexShader, 512, nullptr, infoLog);
        throw std::runtime_error(std::string("Vertex shader error: ") + infoLog);
    }

    unsigned int fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragmentShader, 1, &fragmentShaderSource, nullptr);
    glCompileShader(fragmentShader);
    glGetShaderiv(fragmentShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(fragmentShader, 512, nullptr, infoLog);
        throw std::runtime_error(std::string("Fragment shader error: ") + infoLog);
    }

    shaderProgram_ = glCreateProgram();
    glAttachShader(shaderProgram_, vertexShader);
    glAttachShader(shaderProgram_, fragmentShader);
    glLinkProgram(shaderProgram_);

    glGetProgramiv(shaderProgram_, GL_LINK_STATUS, &success);
    if (!success) {
        glGetProgramInfoLog(shaderProgram_, 512, nullptr, infoLog);
        throw std::runtime_error(std::string("Shader link error: ") + infoLog);
    }

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    glGenVertexArrays(1, &vao_);

    // setting up a texture
    glGenTextures(1, &tex_);
    glBindTexture(GL_TEXTURE_2D, tex_);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA,
        simW_, simH_,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        nullptr);

    glBindTexture(GL_TEXTURE_2D, 0);

    glGenBuffers(1, &pbo_);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_);

    const size_t bufferSize = simW_ * simH_ * sizeof(uchar4);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, bufferSize, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    cudaCheck(
        cudaGraphicsGLRegisterBuffer(&cudaPboResource_, pbo_, cudaGraphicsMapFlagsWriteDiscard), "cudaGraphicsGLRegisterBuffer");
}

bool Renderer::shouldClose() const {
    return glfwWindowShouldClose(window_);
}

uchar4 *Renderer::mapBuffer() {
    cudaCheck(
        cudaGraphicsMapResources(1, &cudaPboResource_, 0),
        "cudaGraphicsMapResources"
    );

    uchar4* devPtr = nullptr;
    size_t numBytes = 0;
    cudaCheck(
        cudaGraphicsResourceGetMappedPointer((void**)(&devPtr), &numBytes, cudaPboResource_), "cudaGraphicsResourceGetMappedPointer");
    return devPtr;
}

void Renderer::unmapAndDraw() {
    cudaCheck(
        cudaGraphicsUnmapResources(1, &cudaPboResource_, 0),"cudaGraphicsUnmapResources");

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_);

    glTexSubImage2D(
        GL_TEXTURE_2D,
        0,
        0, 0,
        simW_, simH_,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        nullptr
        );

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    glUseProgram(shaderProgram_);
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);

    glfwSwapBuffers(window_);
    glfwPollEvents();
}

Renderer::~Renderer() {
    cudaGraphicsUnregisterResource(cudaPboResource_);
    glDeleteBuffers(1, &pbo_);
    glDeleteTextures(1, &tex_);
    glDeleteVertexArrays(1, &vao_);
    glDeleteProgram(shaderProgram_);
    glfwDestroyWindow(window_);
    glfwTerminate();
}

void Renderer::setTitle(const char* title) {
    glfwSetWindowTitle(window_, title);
}

bool Renderer::isKeyPressed(int key) const {
    return glfwGetKey(window_, key) == GLFW_PRESS;
}