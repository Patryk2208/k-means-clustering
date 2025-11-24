//
// Created by patryk on 11/24/25.
//

#include <stdexcept>
#include <rendering/openGLRenderer.hpp>

template<int Dim>
OpenGlRenderer<Dim>::OpenGlRenderer(int width, int height) : width_(width), height_(height) {
    initOpenGL();
}

template<int Dim>
void OpenGlRenderer<Dim>::initOpenGL() {
    // Initialize GLFW
    if (!glfwInit()) {
        throw std::runtime_error("Failed to initialize GLFW");
    }

    // OpenGL context hints
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
    glfwWindowHint(GLFW_RESIZABLE, GL_FALSE);

    // Create window
    window_ = glfwCreateWindow(width_, height_, "OpenGL Renderer", nullptr, nullptr);
    if (!window_) {
        glfwTerminate();
        throw std::runtime_error("Failed to create GLFW window");
    }

    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1); // VSync on

    /*// Initialize GLEW
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        throw std::runtime_error("Failed to initialize GLEW");
    }*/

    // OpenGL basic setup
    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);

    if constexpr (Dim == 3) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
    }

    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // Initialize resources
    initShaders();
    initBuffers();

    initialized_ = true;
}
