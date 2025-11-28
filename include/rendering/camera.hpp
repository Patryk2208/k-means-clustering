//
// Created by patryk on 11/27/25.
//

#ifndef CAMERA_HPP
#define CAMERA_HPP

/*
 * Simple camera for openGL visualization
 */

struct CameraCommon {
    bool isDragging_ = false;
    double lastMouseX_ = 0.0;
    double lastMouseY_ = 0.0;
};

template<int Dim>
struct Camera : CameraCommon {
    static_assert(Dim == 2 || Dim == 3, "OpenGlRenderer can only display 2 or 3 dimensions");
};

template<>
struct  Camera<2> : CameraCommon {
    float panX_ = 0.0f;
    float panY_ = 0.0f;
    float zoom2D_ = 1.0f;
};

template<>
struct  Camera<3> : CameraCommon {
    float radius_ = 5.0f;
    float yaw_ = 0.0f;
    float pitch_ = 0.0f;
    float centerX_ = 0.0f, centerY_ = 0.0f, centerZ_ = 0.0f;
};


template<int Dim>
void scrollCallback(GLFWwindow* window, double xOffset, double yOffset);

template<>
inline void scrollCallback<2>(GLFWwindow* window, double xOffset, double yOffset) {
    auto* state = static_cast<Camera<2>*>(glfwGetWindowUserPointer(window));

    // Zoom Logic
    float zoomFactor = 1.1f;
    if (yOffset > 0) { // Zoom In
        state->zoom2D_ /= zoomFactor;
    } else { // Zoom Out
        state->zoom2D_ *= zoomFactor;
    }
}

template<>
inline void scrollCallback<3>(GLFWwindow* window, double xOffset, double yOffset) {
    auto* state = static_cast<Camera<3>*>(glfwGetWindowUserPointer(window));

    // Zoom Logic
    float zoomFactor = 1.1f;
    if (yOffset > 0) { // Zoom In
        state->radius_ /= zoomFactor;
    } else { // Zoom Out
        state->radius_ *= zoomFactor;
    }
}

template<int Dim>
void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    auto* state = static_cast<Camera<Dim>*>(glfwGetWindowUserPointer(window));

    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        if (action == GLFW_PRESS) {
            state->isDragging_ = true;
            glfwGetCursorPos(window, &state->lastMouseX_, &state->lastMouseY_);
        } else if (action == GLFW_RELEASE) {
            state->isDragging_ = false;
        }
    }
}


template<int Dim>
void cursorPosCallback(GLFWwindow* window, double xpos, double ypos);

template<>
inline void cursorPosCallback<2>(GLFWwindow* window, double xpos, double ypos) {
    auto* state = static_cast<Camera<2>*>(glfwGetWindowUserPointer(window));

    if (state->isDragging_) {
        float deltaX = float(xpos - state->lastMouseX_);
        float deltaY = float(ypos - state->lastMouseY_);

        // 2D Pan Sensitivity (scales with zoom so it feels consistent)
        state->panX_ -= deltaX * 0.002f * state->zoom2D_;
        state->panY_ += deltaY * 0.002f * state->zoom2D_;

        state->lastMouseX_ = xpos;
        state->lastMouseY_ = ypos;
    }
}

template<>
inline void cursorPosCallback<3>(GLFWwindow* window, double xpos, double ypos) {
    auto* state = static_cast<Camera<3>*>(glfwGetWindowUserPointer(window));

    if (state->isDragging_) {
        float deltaX = float(xpos - state->lastMouseX_);
        float deltaY = float(ypos - state->lastMouseY_);

        // 3D Orbit Sensitivity
        state->yaw_   -= deltaX * 0.01f;
        state->pitch_ -= deltaY * 0.01f;

        // Clamp Pitch to prevent flipping
        if (state->pitch_ > 1.5f) state->pitch_ = 1.5f;
        if (state->pitch_ < -1.5f) state->pitch_ = -1.5f;

        state->lastMouseX_ = xpos;
        state->lastMouseY_ = ypos;
    }
}


#endif //CAMERA_HPP
