//
// Created by patryk on 11/24/25.
//

#ifndef OPENGLRENDERER_HPP
#define OPENGLRENDERER_HPP

#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <macros.cuh>

class BaseRenderer {
public:
    virtual ~BaseRenderer() = 0;
    virtual void render() = 0;
    virtual void unmapAllResources() = 0;
    virtual GLuint registerCudaResource(size_t size, size_t typeSize);
};

template<int Dim>
class OpenGlRenderer final : public BaseRenderer {
    static_assert(Dim == 2 || Dim == 3, "OpenGlRenderer can only display 2 or 3 dimensions");
public:
    OpenGlRenderer(int width, int height);
    ~OpenGlRenderer();

    GLuint registerCudaResource(size_t size, size_t typeSize) override;

    void unmapAllResources() override;
    void render() override;

    GLFWwindow* getWindow() const { return window_; }
private:
    void initOpenGL();
    void initShaders();
    void initBuffers();
    void setupVertexAttributes();

    GLFWwindow* window_;
    bool initialized_ = false;

    // OpenGL resources
    GLuint vao_, vbo_, shader_program_;

    // CUDA interop
    cudaGraphicsResource* cuda_resource_ = nullptr;
    void* cuda_mapped_ptr_ = nullptr;
    bool buffer_mapped_ = false;

    // Rendering state
    size_t element_count_ = 0;
    int width_, height_;
};

#endif //OPENGLRENDERER_HPP
