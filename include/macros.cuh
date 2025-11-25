//
// Created by patryk on 11/15/25.
//

#ifndef MACROS_CUH
#define MACROS_CUH

#pragma once
#include <cuda_gl_interop.h>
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
    T* resource_;
    cudaGraphicsResource_t graphicsResource_;
public:
    //todo
    explicit CudaResource(size_t size) {
        graphicsResource_ = nullptr;
        CUDA_CHECK(cudaMalloc(&resource_, size * sizeof(T)));
    }

    explicit CudaResource(GLuint bufferId, unsigned int flags) {
        resource_ = nullptr;
        CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&graphicsResource_, bufferId, flags));
    }

    ~CudaResource() {
        cudaFree(resource_);
    }

    CudaResource(CudaResource&&) = default;
    CudaResource& operator=(CudaResource&&) = default;

    // No copy
    CudaResource(const CudaResource&) = delete;
    CudaResource& operator=(const CudaResource&) = delete;

    // Accessors
    T* get() {
        if (graphicsResource_) {
            void* temp_ptr;
            CUDA_CHECK(cudaGraphicsMapResources(1, &graphicsResource_));
            CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&temp_ptr, nullptr, graphicsResource_));
            return static_cast<T*>(temp_ptr);
        }
        return resource_;
    }
    /*T* operator->() const { return resource_; }
    T& operator*() const { return *resource_; }*/
};

#endif //MACROS_CUH