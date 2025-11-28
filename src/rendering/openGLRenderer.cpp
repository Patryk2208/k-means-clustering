//
// Created by patryk on 11/24/25.
//

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <rendering/openGLRenderer.hpp>
#include "rendering/helpers.hpp"

template<int Dim>
OpenGlRenderer<Dim>::OpenGlRenderer(int width, int height, int N, int k) : width_(width), height_(height) {
    N_ = N;
    k_ = k;
    initOpenGL();
    initShaders();
    initCamera();
    updateModelMatrix();
    updateViewMatrix();
    updateProjectionMatrix();
    initializeClusterColors();
    initialized_ = true;
}

template<int Dim>
OpenGlRenderer<Dim>::~OpenGlRenderer() {
    if (!initialized_) return;

    if (pointsProgram_) {
        glDeleteProgram(pointsProgram_);
        pointsProgram_ = 0;
    }
    if (clustersProgram_) {
        glDeleteProgram(clustersProgram_);
        clustersProgram_ = 0;
    }

    if (pointsVbo_) {
        glDeleteBuffers(1, &pointsVbo_);
        pointsVbo_ = 0;
    }
    if (clustersVbo_) {
        glDeleteBuffers(1, &clustersVbo_);
        clustersVbo_ = 0;
    }
    if (membershipVbo_) {
        glDeleteBuffers(1, &membershipVbo_);
        membershipVbo_ = 0;
    }

    if (pointsVao_) {
        glDeleteVertexArrays(1, &pointsVao_);
        pointsVao_ = 0;
    }
    if (clustersVao_) {
        glDeleteVertexArrays(1, &clustersVao_);
        clustersVao_ = 0;
    }

    if (window_) {
        glfwDestroyWindow(window_);
        window_ = nullptr;
    }

    glfwTerminate();
}

template<int Dim>
void OpenGlRenderer<Dim>::initOpenGL() {
    // Initialize GLFW
    if (!glfwInit()) {
        throw std::runtime_error("Failed to initialize GLFW");
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

    glfwWindowHint(GLFW_DEPTH_BITS, 24);

    window_ = glfwCreateWindow(width_, height_, "KMeans renderer", nullptr, nullptr);
    if (!window_) {
        glfwTerminate();
        throw std::runtime_error("Failed to create GLFW window");
    }

    glfwMakeContextCurrent(window_);

    glfwSwapInterval(1);

    if (!gladLoadGL()) {
        throw std::runtime_error("Failed to initialize GLAD");
    }

    //fullscreen
    glfwSetWindowAttrib(window_, GLFW_DECORATED, GLFW_FALSE);
    glfwMaximizeWindow(window_);

    if constexpr (Dim == 3) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
    }

    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

template<>
void OpenGlRenderer<2>::initShaders() {
    std::string pointVertexShaderPath(SHADERS_ROOT_DIR "/2d/point.vert");
    std::string clusterVertexShaderPath(SHADERS_ROOT_DIR "/2d/cluster.vert");
    std::string baseFragmentShaderPath(SHADERS_ROOT_DIR "/base.frag");
    auto pointVertexShaderCode = parseShaderToString(pointVertexShaderPath);
    auto clusterVertexShaderCode = parseShaderToString(clusterVertexShaderPath);
    auto baseFragmentShaderCode = parseShaderToString(baseFragmentShaderPath);
    compileAndLinkShaders(pointVertexShaderCode, clusterVertexShaderCode, baseFragmentShaderCode);
}

template<>
void OpenGlRenderer<3>::initShaders() {
    std::string pointVertexShaderPath(SHADERS_ROOT_DIR "/3d/point.vert");
    std::string clusterVertexShaderPath(SHADERS_ROOT_DIR "/3d/cluster.vert");
    std::string baseFragmentShaderPath(SHADERS_ROOT_DIR "/base.frag");
    auto pointVertexShaderCode = parseShaderToString(pointVertexShaderPath);
    auto clusterVertexShaderCode = parseShaderToString(clusterVertexShaderPath);
    auto baseFragmentShaderCode = parseShaderToString(baseFragmentShaderPath);
    compileAndLinkShaders(pointVertexShaderCode, clusterVertexShaderCode, baseFragmentShaderCode);
}

template<int Dim>
void OpenGlRenderer<Dim>::compileAndLinkShaders(const std::string &pointVertexShaderCode,
                                                const std::string &clusterVertexShaderCode,
                                                const std::string &baseFragmentShaderCode) {
    auto pvsc = pointVertexShaderCode.c_str();
    auto cvsc = clusterVertexShaderCode.c_str();
    auto bfsc = baseFragmentShaderCode.c_str();

    GLint success;
    //create point vertex shader
    GLuint pointVertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(pointVertexShader, 1, &pvsc, nullptr);
    glCompileShader(pointVertexShader);
    glGetShaderiv(pointVertexShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        throw std::runtime_error("Failed to compile point vertex shader");
    }

    //create cluster vertex shader
    GLuint clusterVertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(clusterVertexShader, 1, &cvsc, nullptr);
    glCompileShader(clusterVertexShader);
    glGetShaderiv(clusterVertexShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        throw std::runtime_error("Failed to compile cluster vertex shader");
    }

    //create base fragment shader
    GLuint baseFragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(baseFragmentShader, 1, &bfsc, nullptr);
    glCompileShader(baseFragmentShader);
    glGetShaderiv(baseFragmentShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        throw std::runtime_error("Failed to compile fragment shader");
    }

    //linking shaders to programs
    pointsProgram_ = glCreateProgram();
    glAttachShader(pointsProgram_, pointVertexShader);
    glAttachShader(pointsProgram_, baseFragmentShader);
    glLinkProgram(pointsProgram_);
    glGetProgramiv(pointsProgram_, GL_LINK_STATUS, &success);
    if (!success) {
        throw std::runtime_error("Failed to link point program");
    }

    clustersProgram_ = glCreateProgram();
    glAttachShader(clustersProgram_, clusterVertexShader);
    glAttachShader(clustersProgram_, baseFragmentShader);
    glLinkProgram(clustersProgram_);
    glGetProgramiv(clustersProgram_, GL_LINK_STATUS, &success);
    if (!success) {
        throw std::runtime_error("Failed to link cluster program");
    }

    uModelMatrix_ = glGetUniformLocation(pointsProgram_, "uModel");
    uViewMatrix_ = glGetUniformLocation(pointsProgram_, "uView");
    uProjectionMatrix_ = glGetUniformLocation(pointsProgram_, "uProjection");
    uClusterColors_ = glGetUniformLocation(pointsProgram_, "clusterColors");

    glDeleteShader(pointVertexShader);
    glDeleteShader(clusterVertexShader);
    glDeleteShader(baseFragmentShader);
}

template<int Dim>
void OpenGlRenderer<Dim>::initCamera() {
    camera_ = Camera<Dim>();
    glfwSetWindowUserPointer(window_, &camera_);

    glfwSetScrollCallback(window_, scrollCallback<Dim>);
    glfwSetMouseButtonCallback(window_, mouseButtonCallback<Dim>);
    glfwSetCursorPosCallback(window_, cursorPosCallback<Dim>);
}

template<int Dim>
void OpenGlRenderer<Dim>::updateModelMatrix() {
    modelMatrix_ = {
        1,0,0,0,
        0,1,0,0,
        0,0,1,0,
        0,0,0,1
    };
}

template<>
void OpenGlRenderer<2>::updateViewMatrix() {
    viewMatrix_ = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        -camera_.panX_, -camera_.panY_, 0.0f, 1.0f
    };
}

template<>
void OpenGlRenderer<3>::updateViewMatrix() {
    glm::vec3 cameraPos(camera_.pitch_, camera_.yaw_, camera_.radius_);
    glm::vec3 target(camera_.centerX_, camera_.centerY_,camera_.centerZ_);
    glm::vec3 up(0.0f, 1.0f, 0.0f);

    auto view = glm::lookAt(cameraPos, target, up);
    const float* source = glm::value_ptr(view);
    std::memcpy(viewMatrix_.data(), source, 16 * sizeof(float));
}

template<>
void OpenGlRenderer<2>::updateProjectionMatrix() {
    float aspect = float(width_) / float(height_);

    float halfH = 1.0f / camera_.zoom2D_;           // world units half height
    float halfW = halfH * aspect;        // maintain aspect

    glm::mat4 proj = glm::ortho(-halfW, halfW, -halfH, halfH, -1.0f, 1.0f);
    const float* source = glm::value_ptr(proj);
    std::memcpy(projectionMatrix_.data(), source, 16 * sizeof(float));
}

template<>
void OpenGlRenderer<3>::updateProjectionMatrix() {
    float aspect = float(width_) / float(height_);
    glm::mat4 proj = glm::perspective(glm::radians(45.0f), aspect, 0.1f, 100000.0f);
    const float* source = glm::value_ptr(proj);
    std::memcpy(projectionMatrix_.data(), source, 16 * sizeof(float));
}


template<int Dim>
void OpenGlRenderer<Dim>::initializeClusterColors() {
    clusterColors_ = {
        0.90f,0.10f,0.10f,
        0.10f,0.90f,0.10f,
        0.10f,0.10f,0.90f,
        0.90f,0.90f,0.10f,
        0.90f,0.10f,0.90f,
        0.10f,0.90f,0.90f,
        0.60f,0.30f,0.10f,
        0.30f,0.60f,0.10f,
        0.10f,0.30f,0.60f,
        0.60f,0.10f,0.30f,
        0.30f,0.10f,0.60f,
        0.10f,0.60f,0.30f,
        0.80f,0.40f,0.40f,
        0.40f,0.80f,0.40f,
        0.40f,0.40f,0.80f,
        0.80f,0.80f,0.40f,
        0.80f,0.40f,0.80f,
        0.40f,0.80f,0.80f,
        0.50f,0.20f,0.70f,
        0.20f,0.70f,0.50f
    };
}

template<int Dim>
void OpenGlRenderer<Dim>::initVbo() const {
    if (pointsInitialized_ && membershipInitialized_ && clustersInitialized_) {
        return;
    }
    throw std::runtime_error("Failed to initialize VBO");
}

template<int Dim>
void OpenGlRenderer<Dim>::initVao() {
    glGenVertexArrays(1, &pointsVao_);
    glBindVertexArray(pointsVao_);

    glBindBuffer(GL_ARRAY_BUFFER, pointsVbo_);
    glVertexAttribLPointer(0, Dim, GL_DOUBLE, Dim * sizeof(double), nullptr);
    glEnableVertexAttribArray(0);

    glBindBuffer(GL_ARRAY_BUFFER, membershipVbo_);
    glVertexAttribIPointer(1, 1, GL_INT, sizeof(int), nullptr);
    glEnableVertexAttribArray(1);

    glBindVertexArray(0);


    glGenVertexArrays(1, &clustersVao_);
    glBindVertexArray(clustersVao_);

    glBindBuffer(GL_ARRAY_BUFFER, clustersVbo_);
    glVertexAttribLPointer(0, Dim, GL_DOUBLE, Dim * sizeof(double), nullptr);
    glEnableVertexAttribArray(0);

    glBindVertexArray(0);
}

template<int Dim>
CudaResource<double> OpenGlRenderer<Dim>::registerCudaResourcePoints(size_t size) {
    glGenBuffers(1, &pointsVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, pointsVbo_);
    glBufferData(GL_ARRAY_BUFFER, size * sizeof(double), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    auto res = CudaResource<double>(pointsVbo_, cudaGLMapFlagsNone);
    pointsInitialized_ = true;
    return res;
}

template<int Dim>
CudaResource<double> OpenGlRenderer<Dim>::registerCudaResourceClusters(size_t size) {
    glGenBuffers(1, &clustersVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, clustersVbo_);
    glBufferData(GL_ARRAY_BUFFER, size * sizeof(double), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    auto res = CudaResource<double>(clustersVbo_, cudaGLMapFlagsNone);
    clustersInitialized_ = true;
    return res;
}

template<int Dim>
CudaResource<int> OpenGlRenderer<Dim>::registerCudaResourceMembership(size_t size) {
    glGenBuffers(1, &membershipVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, membershipVbo_);
    glBufferData(GL_ARRAY_BUFFER, size * sizeof(int), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    auto res = CudaResource<int>(membershipVbo_, cudaGLMapFlagsNone);
    membershipInitialized_ = true;
    return res;
}

template<int Dim>
void OpenGlRenderer<Dim>::startRenderer() {
    initVbo();
    initVao();
    ready_ = true;
}

template<int Dim>
void OpenGlRenderer<Dim>::changeFrame() {
    if (!initialized_ || !window_)
        return;

    if (glfwWindowShouldClose(window_))
        return;

    // 2. Prepare framebuffer
    //glViewport(0, 0, width_, height_);
    glClearColor(0.1f, 0.1f, 0.12f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    /*std::array<float,16> identity = {
        1,0,0,0,
        0,1,0,0,
        0,0,1,0,
        0,0,0,1
    };*/

    glUseProgram(pointsProgram_);

    glUniformMatrix4fv(uModelMatrix_, 1, GL_FALSE, modelMatrix_.data());
    glUniformMatrix4fv(uViewMatrix_, 1, GL_FALSE, viewMatrix_.data());
    glUniformMatrix4fv(uProjectionMatrix_, 1, GL_FALSE, projectionMatrix_.data());
    glUniform3fv(uClusterColors_, MAX_CLUSTERS, clusterColors_.data());

    glBindVertexArray(pointsVao_);
    glDrawArrays(GL_POINTS, 0, N_);


    glUseProgram(clustersProgram_);

    glUniformMatrix4fv(uModelMatrix_, 1, GL_FALSE, modelMatrix_.data());
    glUniformMatrix4fv(uViewMatrix_, 1, GL_FALSE, viewMatrix_.data());
    glUniformMatrix4fv(uProjectionMatrix_, 1, GL_FALSE, projectionMatrix_.data());
    glUniform3fv(uClusterColors_, MAX_CLUSTERS, clusterColors_.data());

    glBindVertexArray(clustersVao_);
    glDrawArrays(GL_POINTS, 0, k_);

    glBindVertexArray(0);
    glUseProgram(0);
    glfwSwapBuffers(window_);
    sleep(1);
}

template<int Dim>
void OpenGlRenderer<Dim>::startDecoupled() {
    glfwSwapInterval(1);

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();

        updateModelMatrix();
        updateViewMatrix();
        updateProjectionMatrix();

        // 2. Prepare framebuffer
        glClearColor(0.1f, 0.1f, 0.12f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        /*std::array<float,16> identity = {
            1,0,0,0,
            0,1,0,0,
            0,0,1,0,
            0,0,0,1
        };*/

        glUseProgram(pointsProgram_);

        glUniformMatrix4fv(uModelMatrix_, 1, GL_FALSE, modelMatrix_.data());
        glUniformMatrix4fv(uViewMatrix_, 1, GL_FALSE, viewMatrix_.data());
        glUniformMatrix4fv(uProjectionMatrix_, 1, GL_FALSE, projectionMatrix_.data());
        glUniform3fv(uClusterColors_, MAX_CLUSTERS, clusterColors_.data());

        glBindVertexArray(pointsVao_);
        glDrawArrays(GL_POINTS, 0, N_);


        glUseProgram(clustersProgram_);

        glUniformMatrix4fv(uModelMatrix_, 1, GL_FALSE, modelMatrix_.data());
        glUniformMatrix4fv(uViewMatrix_, 1, GL_FALSE, viewMatrix_.data());
        glUniformMatrix4fv(uProjectionMatrix_, 1, GL_FALSE, projectionMatrix_.data());
        glUniform3fv(uClusterColors_, MAX_CLUSTERS, clusterColors_.data());

        glBindVertexArray(clustersVao_);
        glDrawArrays(GL_POINTS, 0, k_);

        glBindVertexArray(0);
        glUseProgram(0);
        glfwSwapBuffers(window_);
    }
}



template class OpenGlRenderer<2>;
template class OpenGlRenderer<3>;