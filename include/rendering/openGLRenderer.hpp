//
// Created by patryk on 11/24/25.
//

#ifndef OPENGLRENDERER_HPP
#define OPENGLRENDERER_HPP

#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

template<int Dim>
class OpenGlRenderer final {
    static_assert(Dim == 2 || Dim == 3, "OpenGlRenderer can only display 2 or 3 dimensions");
public:
    OpenGlRenderer(int width, int height);
    ~OpenGlRenderer();

    void subscribeToAlg(BaseAlg* alg) const;
    void unsubscribeFromAlg() const;

    void prepareBuffersForAlg() const; //todo

    void render();
    void clear();
    void swapBuffers();

    void registerCUDABuffer(void* cuda_buffer, size_t element_count, size_t element_stride);
    void unregisterCUDABuffer();
    void* mapCUDABuffer();
    void unmapCUDABuffer();

    bool shouldClose() const;
    void pollEvents();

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
