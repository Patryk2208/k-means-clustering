//
// Created by patryk on 11/26/25.
//

#ifndef TIMER_HPP
#define TIMER_HPP

#include <cuda_runtime.h>

class Timer {
private:
    cudaEvent_t startEvent_;
    cudaEvent_t stopEvent_;
    bool running_;
public:
    Timer();
    ~Timer();
    void start();
    void stop();
    float elapsedTime() const;
};

#endif //TIMER_HPP
