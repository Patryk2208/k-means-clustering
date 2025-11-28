//
// Created by patryk on 11/24/25.

#ifndef OPENGLRENDERER_HPP
#define OPENGLRENDERER_HPP

#include <array>
#include <GLFW/glfw3.h>
#include "rendering/camera.hpp"
#include <macros.cuh>
#include <types.hpp>

/**
 * Base rendering class for proper interface interaction with the algorithm class
 */
class BaseRenderer {
public:
    virtual ~BaseRenderer() {}
    /**
     * Accepts confirmation that the resources are initialized
     */
    virtual void startRenderer() = 0;
    /**
     * Simple frame change in the animation
     */
    virtual void changeFrame() = 0;
    /**
     * Starts a normal openGL interactive visualization
     */
    virtual void startDecoupled() = 0;
    virtual CudaResource<double> registerCudaResourcePoints(size_t size) = 0;
    virtual CudaResource<double> registerCudaResourceClusters(size_t size) = 0;
    virtual CudaResource<int> registerCudaResourceMembership(size_t size) = 0;
};

/**
 * Concrete implementation of the renderer, just a simple openGL pipeline only for either 2D or 3D visualization of
 * points, clusters, memberships
 * @tparam Dim the dimension of each point
 */
template<int Dim>
class OpenGlRenderer final : public BaseRenderer {
    static_assert(Dim == 2 || Dim == 3, "OpenGlRenderer can only display 2 or 3 dimensions");
public:
    OpenGlRenderer(int width, int height, int N, int k);
    ~OpenGlRenderer();

    CudaResource<double> registerCudaResourcePoints(size_t size) override;
    CudaResource<double> registerCudaResourceClusters(size_t size) override;
    CudaResource<int> registerCudaResourceMembership(size_t size) override;

    void startRenderer() override;

    void changeFrame() override;

    void startDecoupled() override;

    GLFWwindow* getWindow() const { return window_; }
private:
    void initOpenGL();
    void initShaders();
    void compileAndLinkShaders(const std::string &pointVertexShaderCode, const std::string &clusterVertexShaderCode,
                               const std::string &baseFragmentShaderCode);
    void initCamera();


    void initVbo() const;
    void initVao();

    // Rendering state
    int width_, height_;
    GLFWwindow* window_;
    bool initialized_ = false;
    bool ready_ = false;

    // Visual info
    std::array<float, 16> modelMatrix_;
    std::array<float, 16> viewMatrix_;
    std::array<float, 16> projectionMatrix_;
    std::array<float, MAX_CLUSTERS*3> clusterColors_;
    GLuint uModelMatrix_;
    GLuint uViewMatrix_;
    GLuint uProjectionMatrix_;
    GLuint uClusterColors_;
    void updateModelMatrix();
    void updateViewMatrix();
    void updateProjectionMatrix();
    void initializeClusterColors();


    // Shader info
    GLuint pointsProgram_ = 0;
    GLuint clustersProgram_ = 0;

    // CUDA interop
    int N_;
    int k_;
    GLuint pointsVao_;
    GLuint pointsVbo_;
    GLuint clustersVao_;
    GLuint clustersVbo_;
    GLuint membershipVbo_;
    bool pointsInitialized_ = false;
    bool membershipInitialized_ = false;
    bool clustersInitialized_ = false;

    // Camera
    Camera<Dim> camera_;
};

#endif //OPENGLRENDERER_HPP
