//
// Created by patryk on 11/15/25.
//

#include "alg/liveAverageImpl.hpp"
#include "kernels/liveAverageImplKernels.cuh"

#include <format>
#include <random>

#include "macros.cuh"
#include "cuda_runtime.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/iterator/constant_iterator.h>

#include "app/logger.hpp"

void LiveAverageImpl::run() const {
    try {
        /*//cuda debug ===========
        int count = 0;
        cudaGetDeviceCount(&count);
        printf("Device count: %d\n", count);

        cudaError_t err = cudaSetDevice(0);
        printf("cudaSetDevice(0): %s\n", cudaGetErrorString(err));
        CUDA_CHECK(cudaFree(nullptr));
        cudaError_t prev = cudaGetLastError();
        if (prev != cudaSuccess) {
            printf("Previous CUDA error: %s\n", cudaGetErrorString(prev));
        }
        size_t free_bytes, total_bytes;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        printf("Free: %zu MB, Total: %zu MB\n", free_bytes / (1024*1024),
                                             total_bytes / (1024*1024));
        //==================*/
        //host variables init
        //c_points, c_clusters and c_membership already initialized
        //c_points is in AoS mode
        for (int i = 0; i < k_; ++i) {
            for (int j = 0; j < n_; ++j) {
                c_clusters_[i * n_ + j] = c_points_[i * n_ + j];
            }
        }

        auto c_membershipChanges = std::make_unique<int>(0);

        //device variables init
        auto d_membershipChanges = CudaResource<int>(1);
        auto d_points = CudaResource<double>(N_ * n_); //AoS
        auto d_clusters = CudaResource<double>(k_ * n_); //AoS
        auto d_membership = CudaResource<int>(N_);
        auto d_clusterSums = CudaResource<double>(k_ * n_); //AoS
        auto d_clusterCount = CudaResource<int>(k_);


        //device variables copy
        CUDA_CHECK(cudaMemset(d_membershipChanges.get(), 0, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_points.get(), c_points_, n_ * N_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_clusters.get(), c_clusters_, n_ * k_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_membership.get(), c_membership_, N_ * sizeof(int), cudaMemcpyHostToDevice));


        //main kernel computations
        // initial reduction of clusterSums and clusterCount
        assignInitialMemberships(d_points.get(), d_membership.get(), d_clusters.get());
        computeClusterSumsAndCount(d_points.get(), d_membership.get(), d_clusters.get(), d_clusterSums.get(), d_clusterCount.get());
        clusterUpdate(d_points.get(), d_clusters.get(), d_clusterSums.get(), d_clusterCount.get());

        printCurrentState(d_points.get(), d_membership.get(), d_clusters.get());
        printClusterMetadata(d_clusterSums.get(), d_clusterCount.get());
        //main loop
        auto counter = 0;
        while (true) {
            CUDA_CHECK(cudaMemset(d_membershipChanges.get(), 0, sizeof(int)));
            *c_membershipChanges = pointUpdate(d_membershipChanges.get(), d_points.get(), d_membership.get(),
                d_clusters.get(), d_clusterSums.get(), d_clusterCount.get());
            if (counter >= maxIterations_ || *c_membershipChanges < membershipChangesThreshold_) {
                break;
            }
            clusterUpdate(d_points.get(), d_clusters.get(), d_clusterSums.get(), d_clusterCount.get());
            counter++;
        }

        //results
        CUDA_CHECK(cudaMemcpy(c_clusters_, d_clusters.get(), n_ * k_ * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_membership_, d_membership.get(), N_ * sizeof(int), cudaMemcpyDeviceToHost));
    }
    catch (CudaException& e) {
        Logger::error(e.what());
        throw;
    }
}

struct aos_to_soa_converter {
    int N;
    int n;
    const double* points_aos;
    double* points_soa;

    __host__ __device__
    aos_to_soa_converter(int N, int n, const double *points_aos, double *points_soa): N(N), n(n),
        points_aos(points_aos), points_soa(points_soa) {}

    __host__ __device__ void operator()(int pointId) const {
        for (int dim = 0; dim < n; ++dim) {
            points_soa[dim * N + pointId] = points_aos[pointId * n + dim];
        }
    }
};

struct soa_to_aos_converter {
    int N;
    int n;
    const double* points_soa;
    double* points_aos;

    __host__ __device__
    soa_to_aos_converter(int N, int n, const double *points_soa, double *points_aos): N(N), n(n),
        points_soa(points_soa), points_aos(points_aos) {}

    __host__ __device__ void operator()(int pointId) const {
        for (int dim = 0; dim < n; ++dim) {
            points_aos[pointId * n + dim] = points_soa[dim * N + pointId];
        }
    }
};

void LiveAverageImpl::assignInitialMemberships(const double *d_points, int *d_membership, const double *d_clusters) const {

    auto initialMembershipBlockSize = dim3(256);
    auto initialMembershipGridSize = dim3((N_ + initialMembershipBlockSize.x - 1) / initialMembershipBlockSize.x);

    calculateInitialMemberships<<<initialMembershipGridSize, initialMembershipBlockSize>>>(
        N_, k_, n_, d_points, d_membership, d_clusters);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
}


void LiveAverageImpl::computeClusterSumsAndCount(const double* d_points, const int* d_membership, const double* d_clusters,//temp
    double* d_clusterSums, int* d_clusterCount) const {
    auto thrust_pointsSoA = thrust::device_vector<double>(N_ * n_);
    auto thrust_membership = thrust::device_vector<int>(d_membership, d_membership + N_);
    auto thrust_clusterCount = thrust::device_ptr<int>(d_clusterCount);
    auto thrust_clusterSums = thrust::device_vector<double>(k_ * n_);

    printCurrentState(d_points, d_membership, d_clusters); //temp
    //convert to SoA
    thrust::for_each(
        thrust::device,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(N_),
        aos_to_soa_converter(N_, n_, d_points, thrust::raw_pointer_cast(thrust_pointsSoA.data()))
    );

    printCurrentState(thrust::raw_pointer_cast(thrust_pointsSoA.data()), d_membership, d_clusters); //temp
    //sort membership and points
    thrust::device_vector<int> sorted_membership;
    for (int dim = 0; dim < n_; ++dim) {
        sorted_membership = thrust_membership;
        thrust::sort_by_key(
            sorted_membership.begin(),
            sorted_membership.end(),
            thrust_pointsSoA.begin() + dim * N_
        );
    }

    printCurrentState(thrust::raw_pointer_cast(thrust_pointsSoA.data()),
                      thrust::raw_pointer_cast(sorted_membership.data()),
                      d_clusters); //temp
    printClusterMetadata(thrust::raw_pointer_cast(thrust_clusterSums.data()), thrust_clusterCount.get());
    //compute cluster counts
    thrust::reduce_by_key(
        sorted_membership.begin(), sorted_membership.end(),
        thrust::make_constant_iterator(1),
        thrust::make_discard_iterator(),
        thrust_clusterCount
    );
    printClusterMetadata(thrust::raw_pointer_cast(thrust_clusterSums.data()), thrust_clusterCount.get());

    //compute cluster sums
    for (int dim = 0; dim < n_; ++dim) {
        thrust::reduce_by_key(
            sorted_membership.begin(), sorted_membership.end(),
            thrust_pointsSoA.begin() + dim * N_,
            thrust::make_discard_iterator(),
            thrust_clusterSums.begin() + dim * k_
        );
    }
    printClusterMetadata(thrust::raw_pointer_cast(thrust_clusterSums.data()), thrust_clusterCount.get());

    //convert clusterSums to AoS
    thrust::for_each(
        thrust::device,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(k_),
        soa_to_aos_converter(k_, n_, thrust::device_pointer_cast(thrust_clusterSums.data()).get(), d_clusterSums)
    );
    printClusterMetadata(d_clusterSums, d_clusterCount);
}


int LiveAverageImpl::pointUpdate(int *d_membershipChanges, const double *d_points, int *d_membership,
                                 const double *d_clusters, double *d_clusterSums, int *d_clusterCount) const {
    //N threads for point update, so
    auto pointsUpdateBlockSize = dim3(256);
    auto pointsUpdateGridSize = dim3((N_ + pointsUpdateBlockSize.x - 1) / pointsUpdateBlockSize.x);

    updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N_, k_, n_, d_membershipChanges, d_points, d_clusters, d_membership, d_clusterSums, d_clusterCount);
    KERNEL_CHECK();
    auto res = 0;
    CUDA_CHECK(cudaMemcpy(&res, d_membershipChanges, sizeof(int), cudaMemcpyDeviceToHost));
    return res;
}


void LiveAverageImpl::clusterUpdate(const double *d_points, double *d_clusters, double *d_clusterSums, const int *d_clusterCount) const {
    //k threads for cluster update
    auto clustersUpdateBlockSize = dim3(32);
    auto clustersUpdateGridSize = dim3((k_ + clustersUpdateBlockSize.x - 1) / clustersUpdateBlockSize.x);

    auto gen = std::default_random_engine(std::random_device{}());
    auto fallbackIndexForEmtpyClusterCase = std::uniform_int_distribution(0, N_)(gen);

    updateClusters<<<clustersUpdateGridSize, clustersUpdateBlockSize>>>(
                N_, k_, n_, fallbackIndexForEmtpyClusterCase, d_points, d_clusters, d_clusterSums, d_clusterCount);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());
}

void LiveAverageImpl::printCurrentState(const double *d_points, const int *d_membership, const double *d_clusters) const {
    auto p_p = new double[N_ * n_];
    auto p_c = new double[k_ * n_];
    auto p_mem = new int[N_];
    CUDA_CHECK(cudaMemcpy(p_p, d_points, N_ * n_ * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(p_c, d_clusters, k_ * n_ * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(p_mem, d_membership, N_ * sizeof(int), cudaMemcpyDeviceToHost));
    std::cout << "points and membership" << std::endl;
    for (int i = 0; i < N_; i++) {
        std::cout << p_mem[i] << " :  ";
        for (int j = 0; j < n_; j++) {
            std::cout << p_p[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }

    std::cout << "clusters" << std::endl;
    for (int i = 0; i < k_; i++) {
        for (int j = 0; j < n_; j++) {
            std::cout << p_c[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
    delete[] p_p;
    delete[] p_c;
    delete[] p_mem;
}

void LiveAverageImpl::printClusterMetadata(const double *d_clusterSums, const int *d_clusterCount) const {
    auto p_s = new double[k_ * n_];
    auto p_c = new int[k_];
    CUDA_CHECK(cudaMemcpy(p_s, d_clusterSums, k_ * n_ * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(p_c, d_clusterCount, k_ * sizeof(int), cudaMemcpyDeviceToHost));

    std::cout << "cluster count and sums" << std::endl;
    for (int i = 0; i < k_; i++) {
        std::cout << p_c[i] << " : ";
        for (int j = 0; j < n_; j++) {
            std::cout << p_s[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
    delete[] p_s;
    delete[] p_c;
}
