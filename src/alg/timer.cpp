//
// Created by patryk on 11/26/25.
//

#include "alg/timer.hpp"

Timer::Timer() {
    running_ = false;
    cudaEventCreate(&startEvent_);
    cudaEventCreate(&stopEvent_);
}

Timer::~Timer() {
    cudaEventDestroy(startEvent_);
    cudaEventDestroy(stopEvent_);
}

void Timer::start() {
    if (running_) return;
    cudaEventRecord(startEvent_);
    running_ = true;
}

void Timer::stop() {
    if (!running_) return;
    cudaEventRecord(stopEvent_);
    cudaEventSynchronize(stopEvent_);
    running_ = false;
}

float Timer::elapsedTime() const {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, startEvent_, stopEvent_) != cudaSuccess) {
        return -1.0f;
    }
    return ms;
}



