//
// Created by patryk on 11/15/25.
//

#ifndef MACROS_CUH
#define MACROS_CUH

#pragma once
#include <cuda_gl_interop.h>
#include <memory>
#include <string>

/*
 * Macros for elegant cuda error handling
 */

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


/**
 * Elegant RAII wrapper for cuda memory allocation
 * Also modified to work as a wrapper for cuda-openGL interop memory manager
 * @tparam T type of the resource
 */
template<typename T>
class CudaResource {
    T* resource_;
    cudaGraphicsResource_t graphicsResource_;
    bool isMapped_ = false;
public:
    //todo
    explicit CudaResource(size_t size) {
        graphicsResource_ = nullptr;
        CUDA_CHECK(cudaMalloc((void**)&resource_, size * sizeof(T)));
    }

    explicit CudaResource(GLuint bufferId, unsigned int flags) {
        resource_ = nullptr;
        CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&graphicsResource_, bufferId, flags));
    }

    ~CudaResource() {
        if (graphicsResource_) {
            if (isMapped_) {
                unmapResource();
            }
            cudaGraphicsUnregisterResource(graphicsResource_);
            return;
        }
        if (resource_) {
            cudaFree(resource_);
        }
    }

    CudaResource(CudaResource&& other) noexcept
        : resource_(other.resource_),
          graphicsResource_(other.graphicsResource_),
          isMapped_(other.isMapped_)
    {
        other.resource_ = nullptr;
        other.graphicsResource_ = nullptr;
        other.isMapped_ = false;
    }

    CudaResource& operator=(CudaResource&&) = delete;
    CudaResource(const CudaResource&) = delete;
    CudaResource& operator=(const CudaResource&) = delete;

    // Accessors
    T* get() {
        if (graphicsResource_) {
            void* temp_ptr;
            if (!isMapped_) {
                CUDA_CHECK(cudaGraphicsMapResources(1, &graphicsResource_));
                isMapped_ = true;
            }
            CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&temp_ptr, nullptr, graphicsResource_));
            return static_cast<T*>(temp_ptr);
        }
        return resource_;
    }
    void unmapResource() {
        if (graphicsResource_ && isMapped_) {
            CUDA_CHECK(cudaGraphicsUnmapResources(1, &graphicsResource_));
            isMapped_ = false;
        }
    }
    cudaGraphicsResource_t getGraphicsResource() const {
        return graphicsResource_;
    }
    /*T* operator->() const { return resource_; }
    T& operator*() const { return *resource_; }*/
};

#endif //MACROS_CUH