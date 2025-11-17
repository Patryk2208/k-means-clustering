//
// Created by patryk on 11/15/25.
//

#ifndef MACROS_CUH
#define MACROS_CUH

#pragma once
#include <memory>
#include <string>


class CudaException : public std::runtime_error {
public:
    CudaException(const std::string& message, const char* file, int line)
        : std::runtime_error(format_message(message, file, line)) {}

private:
    static std::string format_message(const std::string& message, const char* file, int line) {
        return "CUDA Error at " + std::string(file) + ":" + std::to_string(line) + " - " + message;
    }
};

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            throw CudaException( \
                std::string("CUDA error: ") + cudaGetErrorString(error) + \
                " (" + std::to_string(error) + ") in " + #call, \
                __FILE__, __LINE__ \
            ); \
        } \
    } while(0)

#define CUDA_CHECK_LAST_ERROR() \
    do { \
        cudaError_t error = cudaGetLastError(); \
        if (error != cudaSuccess) { \
            throw CudaException( \
                std::string("CUDA error: ") + cudaGetErrorString(error) + \
                " (" + std::to_string(error) + ") in ", \
                __FILE__, __LINE__ \
            ); \
        } \
    } while(0)

#define KERNEL_CHECK() CUDA_CHECK_LAST_ERROR()


//RAII
template<typename T>
class CudaResource {
    std::unique_ptr<T> resource_;
public:
    explicit CudaResource(size_t size) {
        void* raw_ptr = resource_.get();
        CUDA_CHECK(cudaMalloc(&raw_ptr, size * sizeof(T)));
    }

    ~CudaResource() {
        void* raw_ptr = resource_.get();
        cudaFree(raw_ptr);
    }

    CudaResource(CudaResource&&) = default;
    CudaResource& operator=(CudaResource&&) = default;

    // No copy
    CudaResource(const CudaResource&) = delete;
    CudaResource& operator=(const CudaResource&) = delete;

    // Accessors
    T* get() const { return resource_.get(); }
    T* operator->() const { return resource_.get(); }
    T& operator*() const { return *resource_.get(); }
    explicit operator bool() const { return resource_.get() != nullptr; }
};

#endif //MACROS_CUH